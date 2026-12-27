//! Deterministic ChaCha8-seeded particle simulation and billboard builder.

use std::collections::BTreeMap;
use std::f32::consts::TAU;

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zulvox_contract::{TrailComponent, VfxEmitterComponent, scrub_f32, scrub_vec3};

use crate::presets::{parse_hex_rgba_linear, preset_emitter, resolve_emitter};

/// Gentle velocity damping coefficient applied each step (`1 / (1 + k * dt)`).
const DRAG_PER_SEC: f32 = 0.25;
/// Minimum clamped particle lifetime to prevent division by zero during lerp.
const MIN_LIFETIME_S: f32 = 1e-4;
/// Domain separation tag folded into per-draw ChaCha8 seeds.
const RNG_DOMAIN_TAG: &[u8; 8] = b"ZLVX_VFX";

fn is_false(b: &bool) -> bool {
    !*b
}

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
    #[serde(default, skip_serializing_if = "is_false")]
    pub one_shot: bool,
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

/// Single sampled point along a deterministic ribbon trail (`v2.6.0`, `GAP-V1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrailPoint {
    pub pos: [f32; 3],
    pub age: f32,
    pub life: f32,
}

/// Live runtime state for one registered ribbon trail (`v2.6.0`, `GAP-V1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrailRuntime {
    pub id: String,
    pub config: TrailComponent,
    pub points: Vec<TrailPoint>,
}

/// Deterministic CPU-only particle emitter and ribbon trail manager.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VfxSystem {
    emitters: BTreeMap<String, EmitterRuntime>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    trails: BTreeMap<String, TrailRuntime>,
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

    /// Registers (or replaces) a persistent emitter and immediately spawns `comp.burst` if `> 0`.
    pub fn register_emitter(&mut self, id: &str, position: [f32; 3], comp: &VfxEmitterComponent) {
        self.register_emitter_inner(id, position, comp, false);
    }

    /// Registers (or replaces) a one-shot emitter that retires automatically once its particles expire.
    pub fn register_one_shot_emitter(
        &mut self,
        id: &str,
        position: [f32; 3],
        comp: &VfxEmitterComponent,
    ) {
        self.register_emitter_inner(id, position, comp, true);
    }

    /// Marks an existing emitter as one-shot so it retires once all particles expire.
    pub fn mark_one_shot(&mut self, id: &str) -> bool {
        let Some(emitter) = self.emitters.get_mut(id) else {
            return false;
        };
        emitter.one_shot = true;
        true
    }

    fn register_emitter_inner(
        &mut self,
        id: &str,
        position: [f32; 3],
        comp: &VfxEmitterComponent,
        one_shot: bool,
    ) {
        let config = sanitize_config(resolve_emitter(comp));
        let pos = scrub_vec3(position).0;
        let mut runtime = EmitterRuntime {
            id: id.to_string(),
            position: pos,
            config,
            accum: 0.0,
            rng_draws: 0,
            particles: Vec::new(),
            one_shot,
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

    /// Returns a read-only view of all registered ribbon trails in deterministic ID order.
    pub fn trails(&self) -> &BTreeMap<String, TrailRuntime> {
        &self.trails
    }

    /// Returns a read-only reference to a ribbon trail by ID.
    pub fn trail(&self, id: &str) -> Option<&TrailRuntime> {
        self.trails.get(id)
    }

    /// Registers (or replaces) a deterministic ribbon trail sampled at `position`.
    pub fn register_trail(&mut self, id: &str, position: [f32; 3], comp: &TrailComponent) {
        let config = sanitize_trail_config(comp.clone());
        let pos = scrub_vec3(position).0;
        let mut points = Vec::new();
        if config.emitting && config.max_points > 0 && config.lifetime_s > 0.0 {
            points.push(TrailPoint {
                pos,
                age: 0.0,
                life: config.lifetime_s,
            });
        }
        self.trails.insert(
            id.to_string(),
            TrailRuntime {
                id: id.to_string(),
                config,
                points,
            },
        );
    }

    /// Removes a ribbon trail and all of its sampled points.
    pub fn remove_trail(&mut self, id: &str) {
        self.trails.remove(id);
    }

    /// Enables or disables sampling new trail points without clearing existing segments.
    pub fn set_trail_emitting(&mut self, id: &str, emitting: bool) -> bool {
        let Some(trail) = self.trails.get_mut(id) else {
            return false;
        };
        trail.config.emitting = emitting;
        true
    }

    /// Clears all sampled ribbon trail points for `id`.
    pub fn clear_trail(&mut self, id: &str) -> bool {
        let Some(trail) = self.trails.get_mut(id) else {
            return false;
        };
        trail.points.clear();
        true
    }

    /// Advances a ribbon trail's point ages by `dt` seconds and samples `position` when emitting.
    pub fn step_trail_pose(&mut self, id: &str, position: [f32; 3], dt: f32) {
        let Some(trail) = self.trails.get_mut(id) else {
            return;
        };
        let (dt, bad_dt) = scrub_f32(dt);
        if !bad_dt && dt > 0.0 {
            trail.points.retain_mut(|pt| {
                pt.age = scrub_f32(pt.age + dt).0;
                pt.life = scrub_f32(pt.life).0;
                pt.life > 0.0 && pt.age < pt.life
            });
        }
        let max_pts = trail.config.max_points as usize;
        if !trail.config.emitting || max_pts == 0 || trail.config.lifetime_s <= 0.0 {
            return;
        }
        let pos = scrub_vec3(position).0;
        let min_dist = scrub_f32(trail.config.min_vertex_distance).0.max(0.0);
        match trail.points.last() {
            None => {
                trail.points.push(TrailPoint {
                    pos,
                    age: 0.0,
                    life: trail.config.lifetime_s,
                });
            }
            Some(last) => {
                let dx = pos[0] - last.pos[0];
                let dy = pos[1] - last.pos[1];
                let dz = pos[2] - last.pos[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq >= min_dist * min_dist {
                    trail.points.push(TrailPoint {
                        pos,
                        age: 0.0,
                        life: trail.config.lifetime_s,
                    });
                } else if trail.points.len() >= 2
                    && let Some(head) = trail.points.last_mut()
                {
                    // Keep head anchored to entity smoothly without growing point count while nearly still.
                    head.pos = pos;
                    head.age = 0.0;
                }
            }
        }
        if trail.points.len() > max_pts {
            let excess = trail.points.len() - max_pts;
            trail.points.drain(0..excess);
        }
    }

    /// Returns the total number of live ribbon trail sample points across all trails.
    pub fn total_trail_points(&self) -> usize {
        self.trails.values().map(|t| t.points.len()).sum()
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
                one_shot: true,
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

        // Retire exhausted one-shot transient emitters deterministically.
        self.emitters
            .retain(|_, emitter| !emitter.one_shot || !emitter.particles.is_empty());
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
        // Only fold trails when present so scenes/benchmarks without trails preserve bit-exact v2.5 digests.
        if !self.trails.is_empty() {
            hasher.update(b"ZLVX_TRL");
            hasher.update((self.trails.len() as u64).to_le_bytes());
            for trail in self.trails.values() {
                hasher.update((trail.id.len() as u64).to_le_bytes());
                hasher.update(trail.id.as_bytes());
                hasher.update([u8::from(trail.config.emitting)]);
                hasher.update((trail.points.len() as u64).to_le_bytes());
                for pt in &trail.points {
                    hash_vec3(&mut hasher, pt.pos);
                    hash_f32(&mut hasher, pt.age);
                    hash_f32(&mut hasher, pt.life);
                }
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

    /// Builds camera-facing (3D) or XY-planar (2D) ribbon quad strips for all active trails.
    ///
    /// Emits 2 vertices per sample point and 6 double-sided-friendly CCW indices per segment.
    pub fn build_trail_quads(
        &self,
        camera_pos: [f32; 3],
        is_2d: bool,
    ) -> (Vec<VfxBillboardVertex>, Vec<u32>) {
        let cam = scrub_vec3(camera_pos).0;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for trail in self.trails.values() {
            let n = trail.points.len();
            if n < 2 {
                continue;
            }
            let Ok(base) = u32::try_from(vertices.len()) else {
                break;
            };
            if base.checked_add((n as u32).saturating_mul(2)).is_none() {
                break;
            }
            let color_start = scrub_rgba(parse_hex_rgba_linear(&trail.config.color_start));
            let color_end = scrub_rgba(parse_hex_rgba_linear(&trail.config.color_end));
            let w_start = scrub_f32(trail.config.width_start).0.max(0.0);
            let w_end = scrub_f32(trail.config.width_end).0.max(0.0);

            for i in 0..n {
                let p = &trail.points[i];
                let prev = &trail.points[i.saturating_sub(1)].pos;
                let next = &trail.points[(i + 1).min(n - 1)].pos;
                let tangent = normalize_or_default(
                    [next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]],
                    if is_2d {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 0.0, 1.0]
                    },
                );
                let side = if is_2d {
                    normalize_or_default([-tangent[1], tangent[0], 0.0], [0.0, 1.0, 0.0])
                } else {
                    let to_cam = [cam[0] - p.pos[0], cam[1] - p.pos[1], cam[2] - p.pos[2]];
                    let c = [
                        tangent[1] * to_cam[2] - tangent[2] * to_cam[1],
                        tangent[2] * to_cam[0] - tangent[0] * to_cam[2],
                        tangent[0] * to_cam[1] - tangent[1] * to_cam[0],
                    ];
                    let len_sq = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
                    if len_sq > 1e-10 && len_sq.is_finite() {
                        let inv = len_sq.sqrt().recip();
                        scrub_vec3([c[0] * inv, c[1] * inv, c[2] * inv]).0
                    } else {
                        let up_cross = [tangent[2], 0.0, -tangent[0]];
                        normalize_or_default(up_cross, [1.0, 0.0, 0.0])
                    }
                };
                let t = if p.life > 0.0 && p.life.is_finite() {
                    scrub_f32(p.age / p.life).0.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let half = lerp_f32(w_start, w_end, t).max(0.0) * 0.5;
                let color = [
                    lerp_f32(color_start[0], color_end[0], t),
                    lerp_f32(color_start[1], color_end[1], t),
                    lerp_f32(color_start[2], color_end[2], t),
                    lerp_f32(color_start[3], color_end[3], t),
                ];
                let u = scrub_f32(i as f32 / (n - 1) as f32).0;
                let left = scrub_vec3([
                    p.pos[0] - side[0] * half,
                    p.pos[1] - side[1] * half,
                    p.pos[2] - side[2] * half,
                ])
                .0;
                let right = scrub_vec3([
                    p.pos[0] + side[0] * half,
                    p.pos[1] + side[1] * half,
                    p.pos[2] + side[2] * half,
                ])
                .0;
                vertices.push(VfxBillboardVertex {
                    pos: left,
                    uv: [u, 0.0],
                    color,
                });
                vertices.push(VfxBillboardVertex {
                    pos: right,
                    uv: [u, 1.0],
                    color,
                });
            }

            for i in 0..(n - 1) {
                let a = base + (i as u32) * 2;
                let b = a + 1;
                let c = a + 2;
                let d = a + 3;
                indices.extend_from_slice(&[a, b, d, a, d, c]);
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

fn sanitize_trail_config(mut config: TrailComponent) -> TrailComponent {
    config.width_start = scrub_f32(config.width_start).0.max(0.0);
    config.width_end = scrub_f32(config.width_end).0.max(0.0);
    config.lifetime_s = scrub_f32(config.lifetime_s).0.max(MIN_LIFETIME_S);
    config.min_vertex_distance = scrub_f32(config.min_vertex_distance).0.max(0.0);
    config.max_points = config.max_points.min(512);
    config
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

#[cfg(test)]
mod trail_tests {
    use super::*;

    #[test]
    fn trail_sampling_digest_and_quads_are_deterministic() {
        let empty = VfxSystem::new();
        let mut with_emitter = VfxSystem::new();
        with_emitter.register_emitter(
            "e",
            [0.0, 0.0, 0.0],
            &VfxEmitterComponent {
                preset: Some("spark".to_string()),
                rate: 0.0,
                burst: 2,
                lifetime_s: [1.0, 1.0],
                speed: [1.0, 1.0],
                size: [0.2, 0.1],
                gravity: 0.0,
                spread_deg: 20.0,
                color_start: "#ffffff".to_string(),
                color_end: "#00000000".to_string(),
                max_particles: 16,
                looped: false,
                playing: true,
                seed: 42,
            },
        );
        assert!(empty.trails().is_empty());
        assert!(with_emitter.trails().is_empty());

        let cfg = TrailComponent {
            width_start: 0.4,
            width_end: 0.05,
            lifetime_s: 0.5,
            min_vertex_distance: 0.1,
            max_points: 4,
            color_start: "#38bdf8cc".to_string(),
            color_end: "#fbbf2400".to_string(),
            emitting: true,
        };
        let mut a = VfxSystem::new();
        let mut b = VfxSystem::new();
        a.register_trail("hero", [0.0, 0.0, 0.0], &cfg);
        b.register_trail("hero", [0.0, 0.0, 0.0], &cfg);
        for i in 1..=6 {
            let p = [i as f32 * 0.25, 0.0, 0.0];
            a.step_trail_pose("hero", p, 1.0 / 60.0);
            b.step_trail_pose("hero", p, 1.0 / 60.0);
        }
        assert_eq!(a.digest_hex(), b.digest_hex());
        assert_eq!(a.trail("hero").unwrap().points.len(), 4);
        let (v3, i3) = a.build_trail_quads([0.0, 3.0, 5.0], false);
        let (v2, i2) = a.build_trail_quads([0.0, 0.0, 10.0], true);
        assert_eq!(v3.len(), 8);
        assert_eq!(i3.len(), 18);
        assert_eq!(v2.len(), 8);
        assert_eq!(i2.len(), 18);
        assert!(a.set_trail_emitting("hero", false));
        assert!(a.clear_trail("hero"));
        assert_eq!(a.total_trail_points(), 0);
        assert_ne!(a.digest_hex(), b.digest_hex());
    }
}
