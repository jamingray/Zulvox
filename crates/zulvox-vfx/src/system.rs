//! Deterministic ChaCha8-seeded particle simulation and billboard builder.

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zulvox_contract::{VfxEmitterComponent, scrub_f32, scrub_vec3};

use crate::presets::{parse_hex_rgba_linear, preset_emitter, resolve_emitter};

/// Gentle velocity damping coefficient applied each step (`1 / (1 + k * dt)`).
const DRAG_PER_SEC: f32 = 0.25;
/// Minimum clamped particle lifetime to prevent division by zero during lerp.
const MIN_LIFETIME_S: f32 = 1e-4;
/// Domain separation tag folded into per-draw ChaCha8 seeds.
const RNG_DOMAIN_TAG: &[u8; 8] = b"ZLVX_VFX";

/// Single simulated particle instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Particle {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub age: f32,
    pub life: f32,
    pub size_start: f32,
    pub size_end: f32,
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    pub gravity: f32,
}

/// Live runtime state for one registered particle emitter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmitterRuntime {
    pub id: String,
    pub position: [f32; 3],
    pub config: VfxEmitterComponent,
    pub accum: f32,
    pub rng_draws: u64,
    pub particles: Vec<Particle>,
}

/// Lightweight per-emitter diagnostic snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmitterSummary {
    pub id: String,
    pub preset: Option<String>,
    pub active_particles: usize,
    pub max_particles: u32,
}

/// Summary and deterministic state digest across all emitters in a [`VfxSystem`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfxSummary {
    pub emitter_count: usize,
    pub total_particles: usize,
    pub digest: String,
    pub emitters: Vec<EmitterSummary>,
}

/// Camera-facing billboard quad vertex emitted by [`VfxSystem::build_billboards`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VfxBillboardVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// Deterministic CPU-only particle emitter manager.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VfxSystem {
    emitters: BTreeMap<String, EmitterRuntime>,
}

impl VfxSystem {
    /// Creates an empty particle simulation system.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a read-only view of all registered emitters in deterministic ID order.
    pub fn emitters(&self) -> &BTreeMap<String, EmitterRuntime> {
        &self.emitters
    }

    /// Returns a read-only reference to an emitter by ID.
    pub fn emitter(&self, id: &str) -> Option<&EmitterRuntime> {
        self.emitters.get(id)
    }

    /// Registers (or replaces) an emitter and immediately spawns `comp.burst` if `> 0`.
    pub fn register_emitter(&mut self, id: &str, position: [f32; 3], comp: &VfxEmitterComponent) {
        let config = sanitize_config(resolve_emitter(comp));
        let pos = scrub_vec3(position).0;
        let mut runtime = EmitterRuntime {
            id: id.to_string(),
            position: pos,
            config,
            accum: 0.0,
            rng_draws: 0,
            particles: Vec::new(),
        };
        let burst = runtime.config.burst;
        if burst > 0 {
            let seed = runtime.config.seed;
            let cfg = runtime.config.clone();
            spawn_particles(&mut runtime, pos, &cfg, burst, seed);
        }
        self.emitters.insert(id.to_string(), runtime);
    }

    /// Updates an existing emitter's world position. No-op if `id` is absent.
    pub fn set_emitter_pose(&mut self, id: &str, position: [f32; 3]) {
        if let Some(emitter) = self.emitters.get_mut(id) {
            emitter.position = scrub_vec3(position).0;
        }
    }

    /// Removes an emitter and all of its active particles.
    pub fn remove_emitter(&mut self, id: &str) {
        self.emitters.remove(id);
    }

    /// Spawns an immediate burst of up to `count` particles (capped by `max_particles`).
    ///
    /// If `id` does not yet exist, a non-looping one-shot emitter is created with
    /// `rate = 0.0` so the burst plays out and expires cleanly.
    pub fn trigger_burst(
        &mut self,
        id: &str,
        position: [f32; 3],
        preset_or_comp: Option<&VfxEmitterComponent>,
        preset_name: Option<&str>,
        count: u32,
        seed: u64,
    ) {
        let pos = scrub_vec3(position).0;
        let resolved_override = preset_or_comp
            .map(|c| sanitize_config(resolve_emitter(c)))
            .or_else(|| {
                preset_name
                    .and_then(|name| preset_emitter(name, seed))
                    .map(sanitize_config)
            });

        if let Some(emitter) = self.emitters.get_mut(id) {
            let spawn_cfg = resolved_override.unwrap_or_else(|| emitter.config.clone());
            spawn_particles(emitter, pos, &spawn_cfg, count, seed);
        } else {
            let mut config = resolved_override
                .or_else(|| preset_emitter("burst", seed).map(sanitize_config))
                .expect("built-in 'burst' preset must exist");
            config.rate = 0.0;
            config.burst = count;
            config.looped = false;
            config.playing = true;
            config.seed = seed;
            let mut runtime = EmitterRuntime {
                id: id.to_string(),
                position: pos,
                config: config.clone(),
                accum: 0.0,
                rng_draws: 0,
                particles: Vec::new(),
            };
            spawn_particles(&mut runtime, pos, &config, count, seed);
            self.emitters.insert(id.to_string(), runtime);
        }
    }

    /// Advances all emitters and particles by `dt` seconds deterministically.
    ///
    /// Non-finite or non-positive `dt` values are ignored. Existing particles are
    /// integrated with gravity and gentle rational drag, expired particles are
    /// removed, and active looping emitters spawn `rate * dt` new particles up
    /// to `max_particles`.
    pub fn step(&mut self, dt: f32) {
        let (dt, bad_dt) = scrub_f32(dt);
        if bad_dt || dt <= 0.0 {
            return;
        }
        let drag = scrub_f32(1.0 / (1.0 + DRAG_PER_SEC * dt)).0;

        for emitter in self.emitters.values_mut() {
            emitter.position = scrub_vec3(emitter.position).0;
            emitter.accum = scrub_f32(emitter.accum).0.max(0.0);

            emitter.particles.retain_mut(|p| {
                p.age = scrub_f32(p.age + dt).0;
                p.life = scrub_f32(p.life).0;
                if p.life <= 0.0 || p.age >= p.life {
                    return false;
                }
                p.gravity = scrub_f32(p.gravity).0;
                p.vel[1] += p.gravity * dt;
                p.vel[0] *= drag;
                p.vel[1] *= drag;
                p.vel[2] *= drag;
                p.vel = scrub_vec3(p.vel).0;

                p.pos[0] += p.vel[0] * dt;
                p.pos[1] += p.vel[1] * dt;
                p.pos[2] += p.vel[2] * dt;
                p.pos = scrub_vec3(p.pos).0;

                p.size_start = scrub_f32(p.size_start).0.max(0.0);
                p.size_end = scrub_f32(p.size_end).0.max(0.0);
                p.color_start = scrub_rgba(p.color_start);
                p.color_end = scrub_rgba(p.color_end);
                true
            });

            if emitter.config.playing && emitter.config.looped {
                let rate = scrub_f32(emitter.config.rate).0.max(0.0);
                if rate > 0.0 {
                    let accum = scrub_f32(emitter.accum + rate * dt).0.max(0.0);
                    let spawn_f = accum.floor();
                    let leftover = scrub_f32(accum - spawn_f).0.max(0.0);
                    emitter.accum = leftover;

                    let max_cap = emitter.config.max_particles as usize;
                    let available = max_cap.saturating_sub(emitter.particles.len());
                    let spawn_count = if spawn_f >= available as f32 {
                        available
                    } else {
                        spawn_f as usize
                    };
                    if spawn_count > 0 {
                        let cfg = emitter.config.clone();
                        let pos = emitter.position;
                        let seed = cfg.seed;
                        spawn_particles(emitter, pos, &cfg, spawn_count as u32, seed);
                    }
                }
            }
        }
    }

    /// Returns the total number of live particles across all emitters.
    pub fn total_particles(&self) -> usize {
        self.emitters.values().map(|e| e.particles.len()).sum()
    }

    /// Computes a canonical SHA-256 hex digest of the current VFX state.
    ///
    /// Floats are scrubbed and `-0.0` is normalized to `+0.0` before hashing.
    pub fn digest_hex(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update((self.emitters.len() as u64).to_le_bytes());

        for emitter in self.emitters.values() {
            hasher.update((emitter.id.len() as u64).to_le_bytes());
            hasher.update(emitter.id.as_bytes());
            hash_vec3(&mut hasher, emitter.position);
            hash_f32(&mut hasher, emitter.accum);
            hasher.update(emitter.rng_draws.to_le_bytes());
            hasher.update((emitter.particles.len() as u64).to_le_bytes());

            for p in &emitter.particles {
                hash_vec3(&mut hasher, p.pos);
                hash_vec3(&mut hasher, p.vel);
                hash_f32(&mut hasher, p.age);
                hash_f32(&mut hasher, p.life);
                hash_f32(&mut hasher, p.size_start);
                hash_f32(&mut hasher, p.size_end);
                hash_rgba(&mut hasher, p.color_start);
                hash_rgba(&mut hasher, p.color_end);
                hash_f32(&mut hasher, p.gravity);
            }
        }
        hex::encode(hasher.finalize())
    }

    /// Builds a serializable summary snapshot including emitter counts and digest.
    pub fn summary(&self) -> VfxSummary {
        let emitters = self
            .emitters
            .values()
            .map(|e| EmitterSummary {
                id: e.id.clone(),
                preset: e.config.preset.clone(),
                active_particles: e.particles.len(),
                max_particles: e.config.max_particles,
            })
            .collect();
        VfxSummary {
            emitter_count: self.emitters.len(),
            total_particles: self.total_particles(),
            digest: self.digest_hex(),
            emitters,
        }
    }

    /// Builds camera-aligned billboard quads (4 vertices, 6 CCW indices per particle).
    ///
    /// Size and color are linearly interpolated by `t = clamp(age / life, 0.0, 1.0)`.
    /// Basis vectors `cam_right` and `cam_up` are normalized; degenerate vectors
    /// fall back to world `+X` and `+Y` respectively.
    pub fn build_billboards(
        &self,
        cam_right: [f32; 3],
        cam_up: [f32; 3],
    ) -> (Vec<VfxBillboardVertex>, Vec<u32>) {
        let right = normalize_or_default(cam_right, [1.0, 0.0, 0.0]);
        let up = normalize_or_default(cam_up, [0.0, 1.0, 0.0]);

        let total = self.total_particles();
        let mut vertices = Vec::with_capacity(total.saturating_mul(4));
        let mut indices = Vec::with_capacity(total.saturating_mul(6));

        for emitter in self.emitters.values() {
            for p in &emitter.particles {
                let Ok(base) = u32::try_from(vertices.len()) else {
                    return (vertices, indices);
                };
                if base > u32::MAX - 4 {
                    return (vertices, indices);
                }

                let t = if p.life > 0.0 && p.life.is_finite() {
                    scrub_f32(p.age / p.life).0.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let size = lerp_f32(p.size_start, p.size_end, t).max(0.0);
                let half = size * 0.5;
                let color = [
                    lerp_f32(p.color_start[0], p.color_end[0], t),
                    lerp_f32(p.color_start[1], p.color_end[1], t),
                    lerp_f32(p.color_start[2], p.color_end[2], t),
                    lerp_f32(p.color_start[3], p.color_end[3], t),
                ];

                let rx = right[0] * half;
                let ry = right[1] * half;
                let rz = right[2] * half;
                let ux = up[0] * half;
                let uy = up[1] * half;
                let uz = up[2] * half;
                let center = scrub_vec3(p.pos).0;

                // Counter-clockwise quad winding facing `right × up`.
                let bl = scrub_vec3([
                    center[0] - rx - ux,
                    center[1] - ry - uy,
                    center[2] - rz - uz,
                ])
                .0;
                let br = scrub_vec3([
                    center[0] + rx - ux,
                    center[1] + ry - uy,
                    center[2] + rz - uz,
                ])
                .0;
                let tr = scrub_vec3([
                    center[0] + rx + ux,
                    center[1] + ry + uy,
                    center[2] + rz + uz,
                ])
                .0;
                let tl = scrub_vec3([
                    center[0] - rx + ux,
                    center[1] - ry + uy,
                    center[2] - rz + uz,
                ])
                .0;

                vertices.push(VfxBillboardVertex {
                    pos: bl,
                    uv: [0.0, 1.0],
                    color,
                });
                vertices.push(VfxBillboardVertex {
                    pos: br,
                    uv: [1.0, 1.0],
                    color,
                });
                vertices.push(VfxBillboardVertex {
                    pos: tr,
                    uv: [1.0, 0.0],
                    color,
                });
                vertices.push(VfxBillboardVertex {
                    pos: tl,
                    uv: [0.0, 0.0],
                    color,
                });

                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }

        (vertices, indices)
    }
}

fn spawn_particles(
    emitter: &mut EmitterRuntime,
    origin: [f32; 3],
    config: &VfxEmitterComponent,
    count: u32,
    seed: u64,
) {
    let max_cap = emitter.config.max_particles as usize;
    let available = max_cap.saturating_sub(emitter.particles.len());
    let to_spawn = (count as usize).min(available);
    if to_spawn == 0 {
        return;
    }

    let pos = scrub_vec3(origin).0;
    let (life_min, life_max) = ordered_range(config.lifetime_s, MIN_LIFETIME_S);
    let (speed_min, speed_max) = ordered_range(config.speed, 0.0);
    let size_start = scrub_f32(config.size[0]).0.max(0.0);
    let size_end = scrub_f32(config.size[1]).0.max(0.0);
    let gravity = scrub_f32(config.gravity).0;
    let spread_deg = scrub_f32(config.spread_deg).0.clamp(0.0, 180.0);
    let cos_max = spread_deg.to_radians().cos();
    let color_start = scrub_rgba(parse_hex_rgba_linear(&config.color_start));
    let color_end = scrub_rgba(parse_hex_rgba_linear(&config.color_end));

    for _ in 0..to_spawn {
        let mut rng = derive_rng(seed, emitter.rng_draws);
        emitter.rng_draws = emitter.rng_draws.wrapping_add(1);

        let life = rng_range(&mut rng, life_min, life_max);
        let speed = rng_range(&mut rng, speed_min, speed_max);
        let u = rng_f32(&mut rng);
        let cos_theta = 1.0 - u * (1.0 - cos_max);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let phi = rng_f32(&mut rng) * TAU;

        let vel = scrub_vec3([
            sin_theta * phi.cos() * speed,
            cos_theta * speed,
            sin_theta * phi.sin() * speed,
        ])
        .0;

        emitter.particles.push(Particle {
            pos,
            vel,
            age: 0.0,
            life,
            size_start,
            size_end,
            color_start,
            color_end,
            gravity,
        });
    }
}

fn sanitize_config(mut config: VfxEmitterComponent) -> VfxEmitterComponent {
    config.rate = scrub_f32(config.rate).0.max(0.0);
    let (lmin, lmax) = ordered_range(config.lifetime_s, MIN_LIFETIME_S);
    config.lifetime_s = [lmin, lmax];
    let (smin, smax) = ordered_range(config.speed, 0.0);
    config.speed = [smin, smax];
    config.size = [
        scrub_f32(config.size[0]).0.max(0.0),
        scrub_f32(config.size[1]).0.max(0.0),
    ];
    config.gravity = scrub_f32(config.gravity).0;
    config.spread_deg = scrub_f32(config.spread_deg).0.clamp(0.0, 180.0);
    config
}

fn ordered_range(range: [f32; 2], floor: f32) -> (f32, f32) {
    let a = scrub_f32(range[0]).0.max(floor);
    let b = scrub_f32(range[1]).0.max(floor);
    if a <= b { (a, b) } else { (b, a) }
}

fn derive_rng(seed: u64, draw_index: u64) -> ChaCha8Rng {
    let mut key = [0u8; 32];
    key[0..8].copy_from_slice(&seed.to_le_bytes());
    key[8..16].copy_from_slice(&draw_index.to_le_bytes());
    key[16..24].copy_from_slice(RNG_DOMAIN_TAG);
    ChaCha8Rng::from_seed(key)
}

#[inline]
fn rng_f32(rng: &mut ChaCha8Rng) -> f32 {
    ((rng.next_u32() >> 8) as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn rng_range(rng: &mut ChaCha8Rng, min: f32, max: f32) -> f32 {
    scrub_f32(min + (max - min) * rng_f32(rng)).0
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    scrub_f32(a + (b - a) * t).0
}

#[inline]
fn scrub_rgba(c: [f32; 4]) -> [f32; 4] {
    [
        scrub_f32(c[0]).0,
        scrub_f32(c[1]).0,
        scrub_f32(c[2]).0,
        scrub_f32(c[3]).0,
    ]
}

fn normalize_or_default(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let v = scrub_vec3(v).0;
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq <= 1e-12 || !len_sq.is_finite() {
        return fallback;
    }
    let inv = len_sq.sqrt().recip();
    scrub_vec3([v[0] * inv, v[1] * inv, v[2] * inv]).0
}

#[inline]
fn hash_f32(hasher: &mut Sha256, v: f32) {
    hasher.update(scrub_f32(v).0.to_bits().to_le_bytes());
}

#[inline]
fn hash_vec3(hasher: &mut Sha256, v: [f32; 3]) {
    hash_f32(hasher, v[0]);
    hash_f32(hasher, v[1]);
    hash_f32(hasher, v[2]);
}

#[inline]
fn hash_rgba(hasher: &mut Sha256, c: [f32; 4]) {
    hash_f32(hasher, c[0]);
    hash_f32(hasher, c[1]);
    hash_f32(hasher, c[2]);
    hash_f32(hasher, c[3]);
}
