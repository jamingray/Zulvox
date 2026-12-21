use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use zulvox_contract::{TerrainComponent, TerrainOp};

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
