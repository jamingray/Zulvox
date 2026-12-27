use std::sync::Arc;

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use zulvox_contract::{TerrainComponent, TerrainOp, TransformDoc};

/// Row-major heightfield grid centered at local `(0, 0)` spanning
/// `[-size[0] * 0.5, +size[0] * 0.5]` in X and `[-size[1] * 0.5, +size[1] * 0.5]` in Z.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeightfieldGrid {
    pub width: u32,
    pub depth: u32,
    pub size: [f32; 2],
    pub heights: Vec<f32>,
}

impl HeightfieldGrid {
    /// Returns the stored height at integer grid indices `(ix, iz)`, clamped to grid bounds.
    pub fn height_at(&self, ix: u32, iz: u32) -> f32 {
        if self.width == 0 || self.depth == 0 || self.heights.is_empty() {
            return 0.0;
        }
        let cx = ix.min(self.width - 1) as usize;
        let cz = iz.min(self.depth - 1) as usize;
        self.heights[cz * self.width as usize + cx]
    }

    /// Returns the local `(x, z)` position of vertex `(ix, iz)`.
    pub fn vertex_xz(&self, ix: u32, iz: u32) -> [f32; 2] {
        let denom_x = (self.width.saturating_sub(1)).max(1) as f32;
        let denom_z = (self.depth.saturating_sub(1)).max(1) as f32;
        let x = -self.size[0] * 0.5 + (ix as f32 / denom_x) * self.size[0];
        let z = -self.size[1] * 0.5 + (iz as f32 / denom_z) * self.size[1];
        [x, z]
    }

    /// Samples the height at local `(x, z)` via exact barycentric interpolation matching the
    /// rendered triangle grid and Rapier 3D `HeightField` diagonal split, clamped to bounds.
    pub fn sample_height(&self, x: f32, z: f32) -> f32 {
        if self.width == 0 || self.depth == 0 || self.heights.is_empty() {
            return 0.0;
        }
        if self.width == 1 && self.depth == 1 {
            return self.heights[0];
        }
        let sx = self.size[0].max(1e-6);
        let sz = self.size[1].max(1e-6);
        let u = ((x + sx * 0.5) / sx).clamp(0.0, 1.0);
        let v = ((z + sz * 0.5) / sz).clamp(0.0, 1.0);

        let max_ix = self.width.saturating_sub(1);
        let max_iz = self.depth.saturating_sub(1);
        let fx = u * max_ix as f32;
        let fz = v * max_iz as f32;

        let x0 = (fx.floor() as u32).min(max_ix);
        let x1 = (x0 + 1).min(max_ix);
        let z0 = (fz.floor() as u32).min(max_iz);
        let z1 = (z0 + 1).min(max_iz);

        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);

        let h00 = self.height_at(x0, z0);
        let h10 = self.height_at(x1, z0);
        let h01 = self.height_at(x0, z1);
        let h11 = self.height_at(x1, z1);

        // Match Rapier 3D HeightField & build_terrain_mesh diagonal split:
        // tri1 = (i00, i01, i10) for tx + tz <= 1, tri2 = (i01, i11, i10) otherwise.
        let val = if tx + tz <= 1.0 {
            h00 + (h10 - h00) * tx + (h01 - h00) * tz
        } else {
            h11 + (h01 - h11) * (1.0 - tx) + (h10 - h11) * (1.0 - tz)
        };
        scrub_f32(val)
    }

    /// Computes a normalized Y-up surface normal at local `(x, z)` via central differences.
    pub fn sample_normal(&self, x: f32, z: f32) -> [f32; 3] {
        if self.width < 2 || self.depth < 2 {
            return [0.0, 1.0, 0.0];
        }
        let half_x = self.size[0].max(1e-6) * 0.5;
        let half_z = self.size[1].max(1e-6) * 0.5;
        let eps_x = self.size[0].max(1e-6) / (self.width - 1) as f32;
        let eps_z = self.size[1].max(1e-6) / (self.depth - 1) as f32;

        let x_lo = (x - eps_x).max(-half_x);
        let x_hi = (x + eps_x).min(half_x);
        let z_lo = (z - eps_z).max(-half_z);
        let z_hi = (z + eps_z).min(half_z);

        let dx = x_hi - x_lo;
        let dz = z_hi - z_lo;
        let dhdx = if dx > 1e-6 {
            (self.sample_height(x_hi, z) - self.sample_height(x_lo, z)) / dx
        } else {
            0.0
        };
        let dhdz = if dz > 1e-6 {
            (self.sample_height(x, z_hi) - self.sample_height(x, z_lo)) / dz
        } else {
            0.0
        };

        let nx = -dhdx;
        let ny = 1.0_f32;
        let nz = -dhdz;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-6 && len.is_finite() {
            [
                scrub_f32(nx / len),
                scrub_f32(ny / len),
                scrub_f32(nz / len),
            ]
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    /// Returns the terrain slope angle in degrees at local `(x, z)` (`0` = flat, `90` = vertical).
    pub fn slope_deg(&self, x: f32, z: f32) -> f32 {
        let n = self.sample_normal(x, z);
        n[1].clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// Returns `(min_height, max_height)` across the grid (`(0.0, 0.0)` if empty).
    pub fn min_max(&self) -> (f32, f32) {
        let Some(&first) = self.heights.first() else {
            return (0.0, 0.0);
        };
        let mut lo = first;
        let mut hi = first;
        for &h in &self.heights[1..] {
            if h < lo {
                lo = h;
            }
            if h > hi {
                hi = h;
            }
        }
        (lo, hi)
    }
}

mod arc_heightfield_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::HeightfieldGrid;

    pub fn serialize<S>(val: &Arc<HeightfieldGrid>, s: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        val.as_ref().serialize(s)
    }

    pub fn deserialize<'de, D>(d: D) -> Result<Arc<HeightfieldGrid>, D::Error>
    where
        D: Deserializer<'de>,
    {
        HeightfieldGrid::deserialize(d).map(Arc::new)
    }
}

/// Shared, transform-aware prepared terrain surface used across rendering, physics, nav, and scripting (`G5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedTerrain {
    #[serde(with = "arc_heightfield_serde")]
    pub grid: Arc<HeightfieldGrid>,
    /// Column-major 4x4 world matrix (`T * R * S`).
    pub world_matrix: [[f32; 4]; 4],
    /// Column-major 4x4 inverse world matrix.
    pub inv_world_matrix: [[f32; 4]; 4],
    /// Effective positive Y scale extracted from the world transform.
    pub y_scale: f32,
}

impl PreparedTerrain {
    /// Wraps an already-evaluated [`HeightfieldGrid`] with a world [`TransformDoc`].
    pub fn new(grid: Arc<HeightfieldGrid>, world_transform: &TransformDoc) -> Self {
        let world_matrix = transform_to_mat4(world_transform);
        let inv_world_matrix = invert_mat4(world_matrix).unwrap_or(MAT4_IDENTITY);
        let y_scale = if world_transform.scale[1].is_finite() {
            world_transform.scale[1].abs().max(0.001)
        } else {
            1.0
        };
        Self {
            grid,
            world_matrix,
            inv_world_matrix,
            y_scale,
        }
    }

    /// Evaluates `comp` once into an `Arc<HeightfieldGrid>` and binds it to `world_transform`.
    pub fn from_component(comp: &TerrainComponent, world_transform: &TransformDoc) -> Self {
        Self::new(Arc::new(evaluate_terrain(comp)), world_transform)
    }

    /// Wraps an `Arc<HeightfieldGrid>` with an explicit column-major 4x4 `world_matrix`.
    pub fn from_matrix(grid: Arc<HeightfieldGrid>, world_matrix: [[f32; 4]; 4]) -> Self {
        let inv_world_matrix = invert_mat4(world_matrix).unwrap_or(MAT4_IDENTITY);
        let y_col = world_matrix[1];
        let y_len = (y_col[0] * y_col[0] + y_col[1] * y_col[1] + y_col[2] * y_col[2]).sqrt();
        let y_scale = if y_len.is_finite() && y_len > 0.001 {
            y_len
        } else {
            1.0
        };
        Self {
            grid,
            world_matrix,
            inv_world_matrix,
            y_scale,
        }
    }

    /// Wraps an `Arc<HeightfieldGrid>` with composed `parent * local` transforms.
    pub fn from_parent_and_local(
        grid: Arc<HeightfieldGrid>,
        parent: &TransformDoc,
        local: &TransformDoc,
    ) -> Self {
        let world_matrix = mul_mat4(transform_to_mat4(parent), transform_to_mat4(local));
        Self::from_matrix(grid, world_matrix)
    }

    /// Projects a vertical world ray `(world_x, y, world_z)` along `(0, -1, 0)` into terrain
    /// local space via `inv_world_matrix` and returns the world-space hit Y height if inside bounds.
    pub fn sample_world_height(&self, world_x: f32, world_z: f32) -> Option<f32> {
        self.sample_world_point(world_x, world_z).map(|p| p[1])
    }

    /// Projects a vertical world ray at `(world_x, world_z)` onto the terrain surface and returns
    /// the exact world-space `[x, y, z]` intersection point when inside terrain bounds.
    pub fn sample_world_point(&self, world_x: f32, world_z: f32) -> Option<[f32; 3]> {
        if !world_x.is_finite()
            || !world_z.is_finite()
            || self.grid.width == 0
            || self.grid.depth == 0
            || self.grid.heights.is_empty()
        {
            return None;
        }
        let p0 = mul_mat4_point(self.inv_world_matrix, [world_x, 0.0, world_z]);
        let dir = mul_mat4_vector(self.inv_world_matrix, [0.0, -1.0, 0.0]);
        if !p0[0].is_finite()
            || !p0[1].is_finite()
            || !p0[2].is_finite()
            || !dir[0].is_finite()
            || !dir[1].is_finite()
            || !dir[2].is_finite()
            || dir[1].abs() < 1e-6
        {
            return None;
        }

        let (lx, lz) = if dir[0].abs() < 1e-5 && dir[2].abs() < 1e-5 {
            (p0[0], p0[2])
        } else {
            let mut t = -p0[1] / dir[1];
            for _ in 0..6 {
                let cx = p0[0] + dir[0] * t;
                let cz = p0[2] + dir[2] * t;
                let h = self.grid.sample_height(cx, cz);
                t = (h - p0[1]) / dir[1];
            }
            (p0[0] + dir[0] * t, p0[2] + dir[2] * t)
        };

        let half_x = self.grid.size[0] * 0.5;
        let half_z = self.grid.size[1] * 0.5;
        if lx < -half_x - 1e-4 || lx > half_x + 1e-4 || lz < -half_z - 1e-4 || lz > half_z + 1e-4 {
            return None;
        }

        let ly = self.grid.sample_height(lx, lz);
        let wp = mul_mat4_point(self.world_matrix, [lx, ly, lz]);
        if wp[0].is_finite() && wp[1].is_finite() && wp[2].is_finite() {
            Some([scrub_f32(wp[0]), scrub_f32(wp[1]), scrub_f32(wp[2])])
        } else {
            None
        }
    }

    /// Samples the world-space surface normal at `(world_x, world_z)` when inside bounds.
    pub fn sample_world_normal(&self, world_x: f32, world_z: f32) -> Option<[f32; 3]> {
        let wp = self.sample_world_point(world_x, world_z)?;
        let lp = mul_mat4_point(self.inv_world_matrix, wp);
        let ln = self.grid.sample_normal(lp[0], lp[2]);
        // Normal transforms by inverse-transpose of upper 3x3 (rows of inv_world_matrix).
        let inv = self.inv_world_matrix;
        let nx = inv[0][0] * ln[0] + inv[0][1] * ln[1] + inv[0][2] * ln[2];
        let ny = inv[1][0] * ln[0] + inv[1][1] * ln[1] + inv[1][2] * ln[2];
        let nz = inv[2][0] * ln[0] + inv[2][1] * ln[1] + inv[2][2] * ln[2];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-6 && len.is_finite() {
            Some([
                scrub_f32(nx / len),
                scrub_f32(ny / len),
                scrub_f32(nz / len),
            ])
        } else {
            Some([0.0, 1.0, 0.0])
        }
    }
}

/// Evaluates a `TerrainComponent` and pairs it with its world [`TransformDoc`] in a [`PreparedTerrain`].
pub fn prepare_terrain(comp: &TerrainComponent, world_transform: &TransformDoc) -> PreparedTerrain {
    PreparedTerrain::from_component(comp, world_transform)
}

const MAT4_IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Builds a column-major 4x4 TRS matrix matching `TransformDoc` (`T * R * S`).
pub fn transform_to_mat4(t: &TransformDoc) -> [[f32; 4]; 4] {
    let q = t.rotation;
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    let (qx, qy, qz, qw) = if len_sq > 1e-12 && len_sq.is_finite() {
        let inv = len_sq.sqrt().recip();
        (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };

    let xx = qx * qx;
    let yy = qy * qy;
    let zz = qz * qz;
    let xy = qx * qy;
    let xz = qx * qz;
    let yz = qy * qz;
    let wx = qw * qx;
    let wy = qw * qy;
    let wz = qw * qz;

    let sx = if t.scale[0].is_finite() {
        t.scale[0].abs().max(0.001)
    } else {
        1.0
    };
    let sy = if t.scale[1].is_finite() {
        t.scale[1].abs().max(0.001)
    } else {
        1.0
    };
    let sz = if t.scale[2].is_finite() {
        t.scale[2].abs().max(0.001)
    } else {
        1.0
    };

    let px = if t.position[0].is_finite() {
        t.position[0]
    } else {
        0.0
    };
    let py = if t.position[1].is_finite() {
        t.position[1]
    } else {
        0.0
    };
    let pz = if t.position[2].is_finite() {
        t.position[2]
    } else {
        0.0
    };

    [
        [
            (1.0 - 2.0 * (yy + zz)) * sx,
            (2.0 * (xy + wz)) * sx,
            (2.0 * (xz - wy)) * sx,
            0.0,
        ],
        [
            (2.0 * (xy - wz)) * sy,
            (1.0 - 2.0 * (xx + zz)) * sy,
            (2.0 * (yz + wx)) * sy,
            0.0,
        ],
        [
            (2.0 * (xz + wy)) * sz,
            (2.0 * (yz - wx)) * sz,
            (1.0 - 2.0 * (xx + yy)) * sz,
            0.0,
        ],
        [px, py, pz, 1.0],
    ]
}

/// Multiplies two column-major 4x4 matrices (`a * b`).
pub fn mul_mat4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0_f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2] + a[3][r] * b[c][3];
        }
    }
    out
}

#[inline]
pub(crate) fn mul_mat4_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

#[inline]
fn mul_mat4_vector(m: [[f32; 4]; 4], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Inverts a column-major 4x4 matrix, returning `None` if singular.
pub fn invert_mat4(m: [[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    let a00 = m[0][0];
    let a01 = m[0][1];
    let a02 = m[0][2];
    let a03 = m[0][3];
    let a10 = m[1][0];
    let a11 = m[1][1];
    let a12 = m[1][2];
    let a13 = m[1][3];
    let a20 = m[2][0];
    let a21 = m[2][1];
    let a22 = m[2][2];
    let a23 = m[2][3];
    let a30 = m[3][0];
    let a31 = m[3][1];
    let a32 = m[3][2];
    let a33 = m[3][3];

    let b00 = a00 * a11 - a01 * a10;
    let b01 = a00 * a12 - a02 * a10;
    let b02 = a00 * a13 - a03 * a10;
    let b03 = a01 * a12 - a02 * a11;
    let b04 = a01 * a13 - a03 * a11;
    let b05 = a02 * a13 - a03 * a12;
    let b06 = a20 * a31 - a21 * a30;
    let b07 = a20 * a32 - a22 * a30;
    let b08 = a20 * a33 - a23 * a30;
    let b09 = a21 * a32 - a22 * a31;
    let b10 = a21 * a33 - a23 * a31;
    let b11 = a22 * a33 - a23 * a32;

    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;

    Some([
        [
            (a11 * b11 - a12 * b10 + a13 * b09) * inv_det,
            (a02 * b10 - a01 * b11 - a03 * b09) * inv_det,
            (a31 * b05 - a32 * b04 + a33 * b03) * inv_det,
            (a22 * b04 - a21 * b05 - a23 * b03) * inv_det,
        ],
        [
            (a12 * b08 - a10 * b11 - a13 * b07) * inv_det,
            (a00 * b11 - a02 * b08 + a03 * b07) * inv_det,
            (a32 * b02 - a30 * b05 - a33 * b01) * inv_det,
            (a20 * b05 - a22 * b02 + a23 * b01) * inv_det,
        ],
        [
            (a10 * b10 - a11 * b08 + a13 * b06) * inv_det,
            (a01 * b08 - a00 * b10 - a03 * b06) * inv_det,
            (a30 * b04 - a31 * b02 + a33 * b00) * inv_det,
            (a21 * b02 - a20 * b04 - a23 * b00) * inv_det,
        ],
        [
            (a11 * b07 - a10 * b09 - a12 * b06) * inv_det,
            (a00 * b09 - a01 * b07 + a02 * b06) * inv_det,
            (a31 * b01 - a30 * b03 - a32 * b00) * inv_det,
            (a20 * b03 - a21 * b01 + a22 * b00) * inv_det,
        ],
    ])
}

/// Evaluates a `TerrainComponent` deterministically into a centered `HeightfieldGrid`.
pub fn evaluate_terrain(comp: &TerrainComponent) -> HeightfieldGrid {
    let width = comp.width.max(2);
    let depth = comp.depth.max(2);
    let size_x = sanitize_positive(comp.size[0], 1.0);
    let size_z = sanitize_positive(comp.size[1], 1.0);
    let height_scale = if comp.height_scale.is_finite() {
        comp.height_scale
    } else {
        1.0
    };

    let count = (width as usize) * (depth as usize);
    let mut grid = HeightfieldGrid {
        width,
        depth,
        size: [size_x, size_z],
        heights: vec![0.0; count],
    };

    let mut rng = ChaCha8Rng::seed_from_u64(comp.seed);
    let noise = GradientNoise2D::new(&mut rng);

    for (op_idx, op) in comp.ops.iter().enumerate() {
        match op {
            TerrainOp::Fbm {
                octaves,
                frequency,
                amplitude,
                lacunarity,
                gain,
            } => apply_fbm(
                &mut grid,
                &noise,
                op_idx,
                *octaves,
                *frequency,
                *amplitude,
                *lacunarity,
                *gain,
            ),
            TerrainOp::RaiseLower {
                x,
                z,
                radius,
                delta,
                falloff,
            } => apply_raise_lower(&mut grid, *x, *z, *radius, *delta, *falloff),
            TerrainOp::Flatten {
                x,
                z,
                radius,
                target_height,
                blend,
            } => apply_flatten(&mut grid, *x, *z, *radius, *target_height, *blend),
            TerrainOp::Smooth {
                iterations,
                x,
                z,
                radius,
            } => apply_smooth(&mut grid, *iterations, *x, *z, *radius),
            TerrainOp::PathCarve {
                points,
                width: path_width,
                target_height,
                blend,
            } => apply_path_carve(&mut grid, points, *path_width, *target_height, *blend),
            TerrainOp::Terrace { steps, blend } => apply_terrace(&mut grid, *steps, *blend),
            TerrainOp::Clamp { min, max } => apply_clamp(&mut grid, *min, *max),
        }
        for h in &mut grid.heights {
            *h = scrub_f32(*h);
        }
    }

    for h in &mut grid.heights {
        *h = scrub_f32(*h * height_scale);
    }

    grid
}

#[allow(clippy::too_many_arguments)]
fn apply_fbm(
    grid: &mut HeightfieldGrid,
    noise: &GradientNoise2D,
    op_idx: usize,
    octaves: u32,
    frequency: f32,
    amplitude: f32,
    lacunarity: f32,
    gain: f32,
) {
    let octs = octaves.min(16);
    if octs == 0 || !frequency.is_finite() || !amplitude.is_finite() || amplitude == 0.0 {
        return;
    }
    let lac = if lacunarity.is_finite() && lacunarity > 0.0 {
        lacunarity
    } else {
        2.0
    };
    let g = if gain.is_finite() && gain >= 0.0 {
        gain
    } else {
        0.5
    };
    let base_freq = frequency.max(0.0);
    let w = grid.width;
    let d = grid.depth;

    for iz in 0..d {
        for ix in 0..w {
            let [vx, vz] = grid.vertex_xz(ix, iz);
            let mut sum = 0.0_f32;
            let mut norm = 0.0_f32;
            let mut amp = 1.0_f32;
            let mut freq = base_freq;
            for oct in 0..octs {
                let ox = (op_idx as f32) * 113.17 + (oct as f32) * 37.73;
                let oz = (op_idx as f32) * 71.41 + (oct as f32) * 53.19;
                sum += amp * noise.sample(vx * freq + ox, vz * freq + oz);
                norm += amp;
                freq *= lac;
                amp *= g;
            }
            if norm > 0.0 {
                let idx = (iz * w + ix) as usize;
                grid.heights[idx] += (sum / norm) * amplitude;
            }
        }
    }
}

fn apply_raise_lower(
    grid: &mut HeightfieldGrid,
    x: f32,
    z: f32,
    radius: f32,
    delta: f32,
    falloff: f32,
) {
    if !radius.is_finite()
        || radius <= 0.0
        || !x.is_finite()
        || !z.is_finite()
        || !delta.is_finite()
    {
        return;
    }
    let exp = if falloff.is_finite() && falloff > 0.0 {
        falloff
    } else {
        1.0
    };
    let w = grid.width;
    let d = grid.depth;
    for iz in 0..d {
        for ix in 0..w {
            let [vx, vz] = grid.vertex_xz(ix, iz);
            let dist = (vx - x).hypot(vz - z);
            if dist < radius {
                let t = (1.0 - dist / radius).clamp(0.0, 1.0);
                let weight = smoothstep01(t).powf(exp);
                grid.heights[(iz * w + ix) as usize] += delta * weight;
            }
        }
    }
}

fn apply_flatten(
    grid: &mut HeightfieldGrid,
    x: f32,
    z: f32,
    radius: f32,
    target_height: f32,
    blend: f32,
) {
    if !radius.is_finite()
        || radius <= 0.0
        || !x.is_finite()
        || !z.is_finite()
        || !target_height.is_finite()
        || !blend.is_finite()
    {
        return;
    }
    let b = blend.clamp(0.0, 1.0);
    if b == 0.0 {
        return;
    }
    let w = grid.width;
    let d = grid.depth;
    for iz in 0..d {
        for ix in 0..w {
            let [vx, vz] = grid.vertex_xz(ix, iz);
            let dist = (vx - x).hypot(vz - z);
            if dist < radius {
                let t = (1.0 - dist / radius).clamp(0.0, 1.0);
                let weight = smoothstep01(t) * b;
                let idx = (iz * w + ix) as usize;
                grid.heights[idx] = grid.heights[idx] * (1.0 - weight) + target_height * weight;
            }
        }
    }
}

fn apply_smooth(grid: &mut HeightfieldGrid, iterations: u32, x: f32, z: f32, radius: f32) {
    let iters = iterations.min(64);
    if iters == 0 || !x.is_finite() || !z.is_finite() || radius.is_nan() || radius <= 0.0 {
        return;
    }
    let is_global = radius.is_infinite();
    let w = grid.width;
    let d = grid.depth;
    let mut next = vec![0.0_f32; grid.heights.len()];

    for _ in 0..iters {
        for iz in 0..d {
            for ix in 0..w {
                let idx = (iz * w + ix) as usize;
                let cur = grid.heights[idx];
                let weight = if is_global {
                    1.0
                } else {
                    let [vx, vz] = grid.vertex_xz(ix, iz);
                    let dist = (vx - x).hypot(vz - z);
                    if dist >= radius {
                        next[idx] = cur;
                        continue;
                    }
                    smoothstep01((1.0 - dist / radius).clamp(0.0, 1.0))
                };

                let z_min = iz.saturating_sub(1);
                let z_max = (iz + 1).min(d - 1);
                let x_min = ix.saturating_sub(1);
                let x_max = (ix + 1).min(w - 1);
                let mut sum = 0.0_f32;
                let mut count = 0_u32;
                for nz in z_min..=z_max {
                    for nx in x_min..=x_max {
                        sum += grid.heights[(nz * w + nx) as usize];
                        count += 1;
                    }
                }
                let avg = if count > 0 { sum / count as f32 } else { cur };
                next[idx] = cur * (1.0 - weight) + avg * weight;
            }
        }
        grid.heights.copy_from_slice(&next);
    }
}

fn apply_path_carve(
    grid: &mut HeightfieldGrid,
    points: &[[f32; 2]],
    path_width: f32,
    target_height: Option<f32>,
    blend: f32,
) {
    if points.len() < 2 || !path_width.is_finite() || path_width <= 0.0 || !blend.is_finite() {
        return;
    }
    let b = blend.clamp(0.0, 1.0);
    if b == 0.0 {
        return;
    }
    let half_w = path_width * 0.5;
    let core_w = half_w * 0.5;

    let point_heights: Vec<f32> = points
        .iter()
        .map(|p| match target_height {
            Some(h) if h.is_finite() => h,
            _ => grid.sample_height(scrub_f32(p[0]), scrub_f32(p[1])),
        })
        .collect();

    let w = grid.width;
    let d = grid.depth;
    for iz in 0..d {
        for ix in 0..w {
            let [vx, vz] = grid.vertex_xz(ix, iz);
            let mut best_dist = f32::INFINITY;
            let mut best_h = 0.0_f32;

            for seg in 0..(points.len() - 1) {
                let p0 = points[seg];
                let p1 = points[seg + 1];
                if !p0[0].is_finite()
                    || !p0[1].is_finite()
                    || !p1[0].is_finite()
                    || !p1[1].is_finite()
                {
                    continue;
                }
                let abx = p1[0] - p0[0];
                let abz = p1[1] - p0[1];
                let ab_len_sq = abx * abx + abz * abz;
                let t = if ab_len_sq > 1e-8 {
                    (((vx - p0[0]) * abx + (vz - p0[1]) * abz) / ab_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cx = p0[0] + abx * t;
                let cz = p0[1] + abz * t;
                let dist = (vx - cx).hypot(vz - cz);
                if dist < best_dist {
                    best_dist = dist;
                    best_h = point_heights[seg] + (point_heights[seg + 1] - point_heights[seg]) * t;
                }
            }

            if best_dist < half_w {
                let falloff = if best_dist <= core_w {
                    1.0
                } else {
                    let denom = (half_w - core_w).max(1e-6);
                    smoothstep01((1.0 - (best_dist - core_w) / denom).clamp(0.0, 1.0))
                };
                let weight = falloff * b;
                let idx = (iz * w + ix) as usize;
                grid.heights[idx] = grid.heights[idx] * (1.0 - weight) + best_h * weight;
            }
        }
    }
}

fn apply_terrace(grid: &mut HeightfieldGrid, steps: u32, blend: f32) {
    if steps < 2 || !blend.is_finite() {
        return;
    }
    let b = blend.clamp(0.0, 1.0);
    if b == 0.0 {
        return;
    }
    let (min_h, max_h) = grid.min_max();
    let span = max_h - min_h;
    if span <= 1e-6 {
        return;
    }
    let levels = (steps - 1) as f32;
    for h in &mut grid.heights {
        let t = ((*h - min_h) / span).clamp(0.0, 1.0);
        let q = (t * levels).round() / levels;
        let terraced = min_h + q * span;
        *h = *h * (1.0 - b) + terraced * b;
    }
}

fn apply_clamp(grid: &mut HeightfieldGrid, min: f32, max: f32) {
    if !min.is_finite() || !max.is_finite() {
        return;
    }
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    for h in &mut grid.heights {
        *h = h.clamp(lo, hi);
    }
}

/// Deterministic 2D Perlin gradient noise table seeded from a `ChaCha8Rng`.
struct GradientNoise2D {
    perm: [u8; 512],
    grads: [[f32; 2]; 256],
}

impl GradientNoise2D {
    fn new(rng: &mut ChaCha8Rng) -> Self {
        let mut p = [0_u8; 256];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = i as u8;
        }
        // Fisher-Yates shuffle using ChaCha8Rng.
        for i in (1..256).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            p.swap(i, j);
        }
        let mut perm = [0_u8; 512];
        perm[..256].copy_from_slice(&p);
        perm[256..].copy_from_slice(&p);

        let mut grads = [[0.0_f32; 2]; 256];
        for g in &mut grads {
            let unit = (rng.next_u32() as f64) / ((u32::MAX as f64) + 1.0);
            let angle = (unit as f32) * std::f32::consts::TAU;
            *g = [angle.cos(), angle.sin()];
        }

        Self { perm, grads }
    }

    fn grad_dot(&self, ix: i32, iz: i32, dx: f32, dz: f32) -> f32 {
        let xi = ix.rem_euclid(256) as usize;
        let zi = iz.rem_euclid(256) as usize;
        let h = self.perm[self.perm[xi] as usize + zi] as usize;
        let g = self.grads[h];
        g[0] * dx + g[1] * dz
    }

    fn sample(&self, x: f32, z: f32) -> f32 {
        let x0f = x.floor();
        let z0f = z.floor();
        let x0 = x0f as i32;
        let z0 = z0f as i32;
        let fx = x - x0f;
        let fz = z - z0f;

        let u = fade(fx);
        let v = fade(fz);

        let n00 = self.grad_dot(x0, z0, fx, fz);
        let n10 = self.grad_dot(x0 + 1, z0, fx - 1.0, fz);
        let n01 = self.grad_dot(x0, z0 + 1, fx, fz - 1.0);
        let n11 = self.grad_dot(x0 + 1, z0 + 1, fx - 1.0, fz - 1.0);

        let nx0 = n00 + (n10 - n00) * u;
        let nx1 = n01 + (n11 - n01) * u;
        // Scale Perlin 2D range (~[-0.707, +0.707]) close to [-1.0, +1.0].
        ((nx0 + (nx1 - nx0) * v) * std::f32::consts::SQRT_2).clamp(-1.0, 1.0)
    }
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
pub(crate) fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[inline]
fn sanitize_positive(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 1e-4 {
        v
    } else {
        fallback
    }
}

#[inline]
pub(crate) fn scrub_f32(v: f32) -> f32 {
    if !v.is_finite() || v == 0.0 { 0.0 } else { v }
}
