//! Deterministic ChaCha8-seeded instanced foliage scatter generator (`v2.7.0`, `GAP-W1`).
//!
//! Strictly presentation-only (outside `StateDigest`). Produces deterministic transforms
//! suitable for contiguous static `(mesh, material)` GPU instancing & indirect culling.

use glam::{Mat4, Quat, Vec3};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use zulvox_contract::{Component, FoliageAreaShape, FoliageScatterComponent, sample_spline_world};
use zulvox_sim::World;

const MAX_FOLIAGE_INSTANCES: usize = 4096;
const FOLIAGE_RNG_TAG: &[u8; 8] = b"ZLVX_FOL";

/// Single deterministically scattered foliage instance transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoliageInstance {
    pub position: [f32; 3],
    pub yaw_rad: f32,
    pub scale: f32,
}

impl FoliageInstance {
    pub fn model_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::splat(self.scale),
            Quat::from_rotation_y(self.yaw_rad),
            Vec3::from_array(self.position),
        )
    }

    pub fn model_matrix_2d(&self, z: f32) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::new(self.scale, self.scale, 1.0),
            Quat::IDENTITY,
            Vec3::new(self.position[0], self.position[1], z),
        )
    }
}

fn next_f32(rng: &mut ChaCha8Rng) -> f32 {
    ((rng.next_u32() >> 8) as f32) / ((1u32 << 24) as f32)
}

fn rng_from_seed(seed: u64) -> ChaCha8Rng {
    let mut key = [0u8; 32];
    key[0..8].copy_from_slice(&seed.to_le_bytes());
    key[8..16].copy_from_slice(FOLIAGE_RNG_TAG);
    ChaCha8Rng::from_seed(key)
}

/// Computes a deterministic hash of a foliage scatter component and owning transform
/// for caching generated instance lists across frames.
pub fn foliage_cache_key(
    comp: &FoliageScatterComponent,
    entity_pos: [f32; 3],
    entity_rot: [f32; 4],
    entity_scale: [f32; 3],
) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    comp.asset.hash(&mut h);
    comp.seed.hash(&mut h);
    comp.count.hash(&mut h);
    comp.min_spacing.to_bits().hash(&mut h);
    comp.radius.to_bits().hash(&mut h);
    comp.extents[0].to_bits().hash(&mut h);
    comp.extents[1].to_bits().hash(&mut h);
    comp.spline_entity.hash(&mut h);
    comp.spline_width.to_bits().hash(&mut h);
    comp.terrain_entity.hash(&mut h);
    comp.random_yaw.hash(&mut h);
    comp.scale_range[0].to_bits().hash(&mut h);
    comp.scale_range[1].to_bits().hash(&mut h);
    comp.slope_range_deg[0].to_bits().hash(&mut h);
    comp.slope_range_deg[1].to_bits().hash(&mut h);
    if let Some(hr) = comp.height_range {
        hr[0].to_bits().hash(&mut h);
        hr[1].to_bits().hash(&mut h);
    }
    std::mem::discriminant(&comp.area_shape).hash(&mut h);
    for v in entity_pos {
        v.to_bits().hash(&mut h);
    }
    for v in entity_rot {
        v.to_bits().hash(&mut h);
    }
    for v in entity_scale {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

/// Deterministically scatters foliage instances over a box, disc, spline corridor, or terrain heightfield.
pub fn generate_foliage_instances(
    comp: &FoliageScatterComponent,
    world: &World,
    entity_pos: [f32; 3],
    entity_rot: [f32; 4],
    entity_scale: [f32; 3],
) -> Vec<FoliageInstance> {
    if !comp.enabled || comp.count == 0 {
        return Vec::new();
    }
    let target = (comp.count as usize).min(MAX_FOLIAGE_INSTANCES);
    let mut rng = rng_from_seed(comp.seed);
    let min_spacing = comp.min_spacing.max(0.0);
    let min_sp_sq = min_spacing * min_spacing;
    let s_lo = comp.scale_range[0].max(0.01);
    let s_hi = comp.scale_range[1].max(s_lo);
    let is_2d = world.scene.meta.space == zulvox_contract::SceneSpace::TwoD;

    // Lightweight spatial hash grid for fast Poisson-like minimum-spacing rejection.
    let cell = min_spacing.max(0.25);
    let mut buckets: std::collections::HashMap<(i32, i32), Vec<[f32; 3]>> =
        std::collections::HashMap::new();
    let too_close =
        |p: [f32; 3], buckets: &std::collections::HashMap<(i32, i32), Vec<[f32; 3]>>| {
            if min_sp_sq <= 1e-6 {
                return false;
            }
            let cx = (p[0] / cell).floor() as i32;
            let cz = (if is_2d { p[1] } else { p[2] } / cell).floor() as i32;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if let Some(list) = buckets.get(&(cx + dx, cz + dz)) {
                        for q in list {
                            let a = p[0] - q[0];
                            let b = if is_2d { p[1] - q[1] } else { p[2] - q[2] };
                            if a * a + b * b < min_sp_sq {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        };

    let mut out = Vec::with_capacity(target);
    let max_attempts = target.saturating_mul(10).max(32);

    // Pre-fetch optional spline / terrain refs.
    let spline_ref = comp.spline_entity.as_deref().and_then(|sid| {
        let ent = world.entities.get(sid)?;
        let Some(Component::Spline(sp)) = ent.components.get("spline") else {
            return None;
        };
        Some((sp, ent.world_transform))
    });
    let terrain_ref = comp.terrain_entity.as_deref().and_then(|tid| {
        let grid = world.terrain_grids.get(tid)?;
        let ent = world.entities.get(tid)?;
        Some((grid, ent.world_transform))
    });

    for _ in 0..max_attempts {
        if out.len() >= target {
            break;
        }
        let cand: Option<[f32; 3]> = match comp.area_shape {
            FoliageAreaShape::Box => {
                let u = (next_f32(&mut rng) * 2.0 - 1.0) * comp.extents[0].abs();
                let v = (next_f32(&mut rng) * 2.0 - 1.0) * comp.extents[1].abs();
                if is_2d {
                    Some([entity_pos[0] + u, entity_pos[1] + v, entity_pos[2]])
                } else {
                    Some([entity_pos[0] + u, entity_pos[1], entity_pos[2] + v])
                }
            }
            FoliageAreaShape::Disc => {
                let ang = next_f32(&mut rng) * std::f32::consts::TAU;
                let r = next_f32(&mut rng).sqrt() * comp.radius.abs();
                if is_2d {
                    Some([
                        entity_pos[0] + ang.cos() * r,
                        entity_pos[1] + ang.sin() * r,
                        entity_pos[2],
                    ])
                } else {
                    Some([
                        entity_pos[0] + ang.cos() * r,
                        entity_pos[1],
                        entity_pos[2] + ang.sin() * r,
                    ])
                }
            }
            FoliageAreaShape::Spline => {
                let Some((sp, wt)) = spline_ref else {
                    break;
                };
                let t = next_f32(&mut rng);
                let Some(sample) = sample_spline_world(sp, wt.position, wt.rotation, wt.scale, t)
                else {
                    break;
                };
                let side_off = (next_f32(&mut rng) * 2.0 - 1.0) * comp.spline_width.abs();
                if is_2d {
                    let nx = -sample.tangent[1];
                    let ny = sample.tangent[0];
                    Some([
                        sample.position[0] + nx * side_off,
                        sample.position[1] + ny * side_off,
                        entity_pos[2],
                    ])
                } else {
                    let nx = -sample.tangent[2];
                    let nz = sample.tangent[0];
                    let len = (nx * nx + nz * nz).sqrt().max(1e-4);
                    Some([
                        sample.position[0] + (nx / len) * side_off,
                        sample.position[1],
                        sample.position[2] + (nz / len) * side_off,
                    ])
                }
            }
            FoliageAreaShape::Terrain => {
                let Some((grid, wt)) = terrain_ref else {
                    break;
                };
                let sx = wt.scale[0].abs().max(1e-3);
                let sy = wt.scale[1].abs().max(1e-3);
                let sz = wt.scale[2].abs().max(1e-3);
                let lx = (next_f32(&mut rng) - 0.5) * grid.size[0];
                let lz = (next_f32(&mut rng) - 0.5) * grid.size[1];
                let slope = grid.slope_deg(lx, lz);
                if slope < comp.slope_range_deg[0] || slope > comp.slope_range_deg[1] {
                    continue;
                }
                let wy = wt.position[1] + grid.sample_height(lx, lz) * sy;
                if let Some([hmin, hmax]) = comp.height_range
                    && (wy < hmin || wy > hmax)
                {
                    continue;
                }
                Some([wt.position[0] + lx * sx, wy, wt.position[2] + lz * sz])
            }
        };
        let Some(pos) = cand else {
            continue;
        };
        if too_close(pos, &buckets) {
            continue;
        }
        let cx = (pos[0] / cell).floor() as i32;
        let cz = (if is_2d { pos[1] } else { pos[2] } / cell).floor() as i32;
        buckets.entry((cx, cz)).or_default().push(pos);
        let scale = s_lo + (s_hi - s_lo) * next_f32(&mut rng);
        let yaw_rad = if comp.random_yaw && !is_2d {
            next_f32(&mut rng) * std::f32::consts::TAU
        } else {
            0.0
        };
        out.push(FoliageInstance {
            position: pos,
            yaw_rad,
            scale,
        });
    }
    let _ = (entity_rot, entity_scale);
    out
}
