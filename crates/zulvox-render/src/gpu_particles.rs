//! GPU compute particle system (1k–65k curl-noise turbulence, weather presets, flipbooks, soft fade; `v3.3.0`).
//!
//! Strictly presentation-only (outside `StateDigest`).
//!
//! `prepare_and_update` runs at most once per presented frame (before per-camera/split-screen draws)
//! with true zero-dt no-op (`raw_dt <= 1e-7`) and deterministic rewind/reset on `sim_time < last_time`,
//! `scene_revision` change, or `(count, seed)` change. `draw_for_camera` purely renders the
//! already-updated particle buffer for each camera view.

use std::collections::HashMap;
use std::sync::RwLock;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;
use zulvox_contract::{GpuParticlePreset, GpuParticlesComponent};

use crate::geometry::parse_hex_color_linear;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuParticle {
    pos_age: [f32; 4],
    vel_life: [f32; 4],
    meta: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuParticleUniforms {
    view_proj: [[f32; 4]; 4],
    cam_right_dt: [f32; 4],
    cam_up_time: [f32; 4],
    origin_count: [f32; 4],
    bounds_gravity: [f32; 4],
    velocity_turb: [f32; 4],
    turb_freq_soft_bounce_col: [f32; 4],
    size_life: [f32; 4],
    color_start: [f32; 4],
    color_end: [f32; 4],
    flipbook_seed: [f32; 4],
    screen_near_far: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
pub struct GpuParticleCameraUniforms {
    pub view_proj: Mat4,
    pub cam_right: [f32; 3],
    pub cam_up: [f32; 3],
    pub width: u32,
    pub height: u32,
    pub near: f32,
    pub far: f32,
    pub camera_ortho: bool,
}

const GPU_PARTICLES_CS_WGSL: &str = r#"
struct Particle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    extra: vec4<f32>,
}

struct ParticleUniforms {
    view_proj: mat4x4<f32>,
    cam_right_dt: vec4<f32>,
    cam_up_time: vec4<f32>,
    origin_count: vec4<f32>,
    bounds_gravity: vec4<f32>,
    velocity_turb: vec4<f32>,
    turb_freq_soft_bounce_col: vec4<f32>,
    size_life: vec4<f32>,
    color_start: vec4<f32>,
    color_end: vec4<f32>,
    flipbook_seed: vec4<f32>,
    screen_near_far: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u: ParticleUniforms;
@group(0) @binding(1)
var<storage, read_write> particles: array<Particle>;

fn hash3(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + vec3<f32>(dot(q, q.yxz + vec3<f32>(33.33)));
    return fract((q.xxy + q.yxx) * q.zyx) * 2.0 - vec3<f32>(1.0);
}

fn curl_noise(p: vec3<f32>, t: f32) -> vec3<f32> {
    let q = p + vec3<f32>(t * 0.25, t * 0.17, -t * 0.21);
    return vec3<f32>(
        sin(q.y * 1.7 + q.z * 1.3) * cos(q.z * 0.9),
        cos(q.z * 1.5 - q.x * 1.1) * sin(q.x * 0.8),
        sin(q.x * 1.9 + q.y * 1.2) * cos(q.y * 1.1),
    );
}

@compute @workgroup_size(64)
fn cs_step_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u32(u.origin_count.w);
    if (idx >= count) {
        return;
    }
    var p = particles[idx];
    let dt = max(u.cam_right_dt.w, 0.0);
    let t = u.cam_up_time.w;
    let bounds = u.bounds_gravity.xyz;
    let grav = u.bounds_gravity.w;
    let base_vel = u.velocity_turb.xyz;
    let turb_str = u.velocity_turb.w;
    let turb_freq = u.turb_freq_soft_bounce_col.x;

    let curl = curl_noise(p.pos_age.xyz * turb_freq, t);
    var vel = p.vel_life.xyz + curl * (turb_str * dt);
    vel.y = vel.y + grav * dt;
    var pos = p.pos_age.xyz + vel * dt;
    var age = p.pos_age.w + dt;
    let life = max(p.vel_life.w, 0.25);

    if (age >= life || abs(pos.x - u.origin_count.x) > bounds.x || abs(pos.y - u.origin_count.y) > bounds.y || abs(pos.z - u.origin_count.z) > bounds.z) {
        let h = hash3(vec3<f32>(f32(idx) * 0.13 + u.flipbook_seed.z, t * 0.71, age * 1.37));
        pos = u.origin_count.xyz + h * bounds;
        vel = base_vel + h * vec3<f32>(0.25, 0.15, 0.25);
        age = 0.0;
    }
    particles[idx] = Particle(vec4<f32>(pos, age), vec4<f32>(vel, life), p.extra);
}
"#;

const GPU_PARTICLES_RS_WGSL: &str = r#"
struct Particle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    extra: vec4<f32>,
}

struct ParticleUniforms {
    view_proj: mat4x4<f32>,
    cam_right_dt: vec4<f32>,
    cam_up_time: vec4<f32>,
    origin_count: vec4<f32>,
    bounds_gravity: vec4<f32>,
    velocity_turb: vec4<f32>,
    turb_freq_soft_bounce_col: vec4<f32>,
    size_life: vec4<f32>,
    color_start: vec4<f32>,
    color_end: vec4<f32>,
    flipbook_seed: vec4<f32>,
    screen_near_far: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u: ParticleUniforms;
@group(0) @binding(1)
var<storage, read> particles: array<Particle>;
@group(0) @binding(2)
var t_tex: texture_2d<f32>;
@group(0) @binding(3)
var t_depth: texture_depth_2d;
@group(0) @binding(4)
var s_lin: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) view_depth: f32,
    @location(3) local_uv: vec2<f32>,
}

@vertex
fn vs_particle(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5, -0.5),
        vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5,  0.5),
    );
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 0.0),
    );
    let p = particles[iid];
    let age01 = clamp(p.pos_age.w / max(p.vel_life.w, 0.25), 0.0, 1.0);
    let size = mix(u.size_life.x, u.size_life.y, p.extra.x);
    let corner = corners[vid] * size;
    let world = p.pos_age.xyz + u.cam_right_dt.xyz * corner.x + u.cam_up_time.xyz * corner.y;
    let clip = u.view_proj * vec4<f32>(world, 1.0);

    let cols = max(u.flipbook_seed.x, 1.0);
    let rows = max(u.flipbook_seed.y, 1.0);
    let total_frames = cols * rows;
    let frame = min(floor(age01 * total_frames), total_frames - 1.0);
    let fx = frame % cols;
    let fy = floor(frame / cols);
    let raw_uv = uvs[vid];
    let uv = vec2<f32>((fx + raw_uv.x) / cols, (fy + raw_uv.y) / rows);

    let fade_env = sin(age01 * 3.14159265);
    var col = mix(u.color_start, u.color_end, age01);
    col.a = col.a * fade_env;

    var out: VsOut;
    out.clip_pos = clip;
    out.uv = uv;
    out.color = col;
    out.view_depth = clip.w;
    out.local_uv = raw_uv;
    return out;
}

@fragment
fn fs_particle(in: VsOut) -> @location(0) vec4<f32> {
    let centered = (in.local_uv - vec2<f32>(0.5)) * 2.0;
    let radial = clamp(1.0 - dot(centered, centered), 0.0, 1.0);
    let tex_col = textureSample(t_tex, s_lin, in.uv);
    let soft = radial * radial;
    var alpha = in.color.a * soft * soft * tex_col.a * 0.42;

    let soft_fade = u.turb_freq_soft_bounce_col.y;
    if (soft_fade > 0.01) {
        let px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0, 0), vec2<i32>(max(i32(u.screen_near_far.x) - 1, 0), max(i32(u.screen_near_far.y) - 1, 0)));
        let raw_d = textureLoad(t_depth, px, 0);
        let near = u.screen_near_far.z;
        let far = u.screen_near_far.w;
        let scene_lin = (near * far) / max(far - raw_d * (far - near), 1e-4);
        let diff = scene_lin - in.view_depth;
        if (diff < 0.0 && raw_d < 0.9999) {
            discard;
        }
        alpha = alpha * clamp(diff / soft_fade, 0.0, 1.0);
    }
    if (alpha < 0.01) {
        discard;
    }
    return vec4<f32>(in.color.rgb * tex_col.rgb * 0.85, alpha);
}
"#;

struct ParticleEmitterGpu {
    count: u32,
    seed: u64,
    scene_revision: u64,
    buffer: wgpu::Buffer,
    compute_uniform_buf: wgpu::Buffer,
    last_time: f32,
}

pub struct GpuParticlesPass {
    render_shader: wgpu::ShaderModule,
    compute_bgl: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
    render_bgl: wgpu::BindGroupLayout,
    render_layout: wgpu::PipelineLayout,
    render_pipelines: RwLock<HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>>,
    sampler: wgpu::Sampler,
    emitters: HashMap<String, ParticleEmitterGpu>,
    last_scene_gen: u64,
    elapsed_s: f32,
    total_compute_dispatches: u64,
    last_frame_compute_dispatches: u64,
}

pub type GpuParticleSystem = GpuParticlesPass;

fn preset_params(preset: GpuParticlePreset, cfg: &GpuParticlesComponent) -> ([f32; 3], f32, f32) {
    match preset {
        GpuParticlePreset::Rain => ([0.0, -14.0, 0.0], -6.0, 0.4),
        GpuParticlePreset::Snow => ([0.35, -1.6, 0.1], -0.25, 0.9),
        GpuParticlePreset::Embers => (cfg.velocity, cfg.gravity.max(0.05), cfg.turbulence_strength),
        GpuParticlePreset::Spores => ([0.15, 0.35, 0.0], 0.0, cfg.turbulence_strength.max(0.8)),
        GpuParticlePreset::Dust => ([0.25, 0.08, 0.05], -0.02, cfg.turbulence_strength),
        GpuParticlePreset::Custom => (cfg.velocity, cfg.gravity, cfg.turbulence_strength),
    }
}

impl GpuParticlesPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-gpu-particles-cs-wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_PARTICLES_CS_WGSL.into()),
        });
        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-gpu-particles-rs-wgsl"),
            source: wgpu::ShaderSource::Wgsl(GPU_PARTICLES_RS_WGSL.into()),
        });
        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-gp-cs-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cs_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-gp-cs-layout"),
            bind_group_layouts: &[Some(&compute_bgl)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-gp-cs-pipe"),
            layout: Some(&cs_layout),
            module: &compute_shader,
            entry_point: Some("cs_step_particles"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-gp-rs-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-gp-rs-layout"),
            bind_group_layouts: &[Some(&render_bgl)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-gp-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            render_shader,
            compute_bgl,
            compute_pipeline,
            render_bgl,
            render_layout,
            render_pipelines: RwLock::new(HashMap::new()),
            sampler,
            emitters: HashMap::new(),
            last_scene_gen: u64::MAX,
            elapsed_s: 0.0,
            total_compute_dispatches: 0,
            last_frame_compute_dispatches: 0,
        }
    }

    pub fn clear_for_scene_gen(&mut self, scene_gen: u64) {
        if self.last_scene_gen != scene_gen {
            self.emitters.clear();
            self.last_scene_gen = scene_gen;
        }
    }

    pub fn total_compute_dispatches(&self) -> u64 {
        self.total_compute_dispatches
    }

    pub fn last_frame_compute_dispatches(&self) -> u64 {
        self.last_frame_compute_dispatches
    }

    pub fn emitter_last_time(&self, emitter_id: &str) -> Option<f32> {
        self.emitters.get(emitter_id).map(|e| e.last_time)
    }

    pub fn emitter_scene_revision(&self, emitter_id: &str) -> Option<u64> {
        self.emitters.get(emitter_id).map(|e| e.scene_revision)
    }

    pub fn emitter_count(&self, emitter_id: &str) -> Option<u32> {
        self.emitters.get(emitter_id).map(|e| e.count)
    }

    pub fn readback_emitter_bytes(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        emitter_id: &str,
    ) -> Option<Vec<u8>> {
        let em = self.emitters.get(emitter_id)?;
        let size = (em.count as u64) * (std::mem::size_of::<GpuParticle>() as u64);
        if size == 0 {
            return Some(Vec::new());
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-gp-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("zulvox-gp-readback-enc"),
        });
        encoder.copy_buffer_to_buffer(&em.buffer, 0, &staging, 0, size);
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?.to_vec();
        staging.unmap();
        Some(data)
    }

    fn ensure_pipeline(&self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        {
            let guard = self.render_pipelines.read().expect("render_pipelines read");
            if guard.contains_key(&format) {
                return;
            }
        }
        let mut guard = self
            .render_pipelines
            .write()
            .expect("render_pipelines write");
        if guard.contains_key(&format) {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-gp-rs-pipe"),
            layout: Some(&self.render_layout),
            vertex: wgpu::VertexState {
                module: &self.render_shader,
                entry_point: Some("vs_particle"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.render_shader,
                entry_point: Some("fs_particle"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        guard.insert(format, pipe);
    }

    fn init_particles(origin: [f32; 3], cfg: &GpuParticlesComponent) -> Vec<GpuParticle> {
        let count = cfg.count.clamp(1, 65_536) as usize;
        let mut out = Vec::with_capacity(count);
        let mut state = cfg.seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next01 = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let (base_vel, _, _) = preset_params(cfg.preset, cfg);
        let life_min = cfg.lifetime_range[0].max(0.25);
        let life_max = cfg.lifetime_range[1].max(life_min);
        for _ in 0..count {
            let rx = (next01() * 2.0 - 1.0) * cfg.bounds_extents[0];
            let ry = (next01() * 2.0 - 1.0) * cfg.bounds_extents[1];
            let rz = (next01() * 2.0 - 1.0) * cfg.bounds_extents[2];
            let life = life_min + next01() * (life_max - life_min);
            let age = next01() * life;
            let sz_mix = next01();
            out.push(GpuParticle {
                pos_age: [origin[0] + rx, origin[1] + ry, origin[2] + rz, age],
                vel_life: [
                    base_vel[0] + (next01() - 0.5) * 0.4,
                    base_vel[1] + (next01() - 0.5) * 0.3,
                    base_vel[2] + (next01() - 0.5) * 0.4,
                    life,
                ],
                meta: [sz_mix, 0.0, 0.0, 0.0],
            });
        }
        out
    }

    fn build_uniforms(
        origin: [f32; 3],
        count: u32,
        cfg: &GpuParticlesComponent,
        dt: f32,
        sim_time: f32,
        camera: Option<&GpuParticleCameraUniforms>,
    ) -> GpuParticleUniforms {
        let (base_vel, grav, turb_str) = preset_params(cfg.preset, cfg);
        let c0 = parse_hex_color_linear(&cfg.color_start);
        let c1 = parse_hex_color_linear(&cfg.color_end);
        let fb = cfg.flipbook_grid.unwrap_or([1, 1]);
        let (view_proj, cam_right, cam_up, width, height, near, far, camera_ortho) = match camera {
            Some(c) => (
                c.view_proj.to_cols_array_2d(),
                c.cam_right,
                c.cam_up,
                c.width,
                c.height,
                c.near,
                c.far,
                c.camera_ortho,
            ),
            None => (
                Mat4::IDENTITY.to_cols_array_2d(),
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1,
                1,
                0.1,
                100.0,
                false,
            ),
        };
        GpuParticleUniforms {
            view_proj,
            cam_right_dt: [cam_right[0], cam_right[1], cam_right[2], dt],
            cam_up_time: [cam_up[0], cam_up[1], cam_up[2], sim_time],
            origin_count: [origin[0], origin[1], origin[2], count as f32],
            bounds_gravity: [
                cfg.bounds_extents[0],
                cfg.bounds_extents[1],
                cfg.bounds_extents[2],
                grav,
            ],
            velocity_turb: [base_vel[0], base_vel[1], base_vel[2], turb_str],
            turb_freq_soft_bounce_col: [
                cfg.turbulence_frequency,
                if camera_ortho {
                    0.0
                } else {
                    cfg.soft_depth_fade
                },
                cfg.collision_bounce,
                if cfg.depth_collision { 1.0 } else { 0.0 },
            ],
            size_life: [
                cfg.size_range[0],
                cfg.size_range[1],
                cfg.lifetime_range[0],
                cfg.lifetime_range[1],
            ],
            color_start: c0,
            color_end: c1,
            flipbook_seed: [
                fb[0].max(1) as f32,
                fb[1].max(1) as f32,
                (cfg.seed % 1024) as f32,
                0.0,
            ],
            screen_near_far: [
                width.max(1) as f32,
                height.max(1) as f32,
                near.max(0.01),
                far.max(near.max(0.01) + 1.0),
            ],
        }
    }

    /// Runs once per presented frame (before any camera/split-screen tile loops).
    ///
    /// - Re-initializes deterministically on `sim_time < last_time - 1e-6`, `scene_revision` change,
    ///   or `(count, seed)` change.
    /// - Performs a true zero-dt no-op (`0` compute dispatches) when `raw_dt <= 1e-7`.
    pub fn prepare_and_update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        items: &[(&str, [f32; 3], &GpuParticlesComponent)],
        sim_time: f32,
        scene_revision: u64,
    ) {
        self.last_frame_compute_dispatches = 0;
        if !sim_time.is_finite() {
            return;
        }
        if self.last_scene_gen != scene_revision {
            self.emitters.clear();
            self.last_scene_gen = scene_revision;
            self.elapsed_s = sim_time;
        }
        if items.is_empty() {
            if sim_time < self.elapsed_s - 1e-6 {
                self.elapsed_s = sim_time;
            }
            return;
        }
        self.elapsed_s = sim_time;

        for &(eid, origin, cfg) in items {
            if !cfg.enabled || cfg.count == 0 {
                continue;
            }
            let count = cfg.count.clamp(1, 65_536);

            let (need_alloc, need_reset) = match self.emitters.get(eid) {
                None => (true, true),
                Some(em) if em.count != count => (true, true),
                Some(em)
                    if em.seed != cfg.seed
                        || em.scene_revision != scene_revision
                        || sim_time < em.last_time - 1e-6 =>
                {
                    (false, true)
                }
                Some(_) => (false, false),
            };

            if need_reset {
                let init = Self::init_particles(origin, cfg);
                if need_alloc {
                    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("zulvox-gp-buf"),
                        contents: bytemuck::cast_slice(&init),
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                    });
                    let init_u = Self::build_uniforms(origin, count, cfg, 0.0, sim_time, None);
                    let compute_uniform_buf =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("zulvox-gp-cs-u"),
                            contents: bytemuck::bytes_of(&init_u),
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        });
                    self.emitters.insert(
                        eid.to_string(),
                        ParticleEmitterGpu {
                            count,
                            seed: cfg.seed,
                            scene_revision,
                            buffer,
                            compute_uniform_buf,
                            last_time: sim_time,
                        },
                    );
                } else if let Some(em) = self.emitters.get_mut(eid) {
                    queue.write_buffer(&em.buffer, 0, bytemuck::cast_slice(&init));
                    em.seed = cfg.seed;
                    em.scene_revision = scene_revision;
                    em.last_time = sim_time;
                }
                // On initialization/rewind, particles start at exact initial state for `sim_time`
                // (`raw_dt == 0.0 <= 1e-7`), so no compute dispatch is performed.
                continue;
            }

            let em = self.emitters.get_mut(eid).expect("emitter present");
            let raw_dt = sim_time - em.last_time;
            if raw_dt <= 1e-7 {
                // True zero-dt no-op: paused simulation, repeated capture, or zero elapsed time.
                continue;
            }
            let dt = raw_dt.min(0.05);
            em.last_time = sim_time;

            let uniforms = Self::build_uniforms(origin, count, cfg, dt, sim_time, None);
            queue.write_buffer(&em.compute_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

            let cs_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-gp-cs-bg"),
                layout: &self.compute_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: em.compute_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: em.buffer.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zulvox-gp-cs"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, &cs_bg, &[]);
            cpass.dispatch_workgroups(count.div_ceil(64), 1, 1);
            self.total_compute_dispatches = self.total_compute_dispatches.saturating_add(1);
            self.last_frame_compute_dispatches =
                self.last_frame_compute_dispatches.saturating_add(1);
        }
    }

    /// Purely binds the already-updated particle buffer + per-camera uniforms and encodes the
    /// render pass for a single camera view.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_for_camera(
        &self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        items: &[(&str, [f32; 3], &GpuParticlesComponent, &wgpu::TextureView)],
        camera_uniforms: &GpuParticleCameraUniforms,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) {
        if items.is_empty() {
            return;
        }
        self.ensure_pipeline(device, format);
        let pipes = self.render_pipelines.read().expect("render_pipelines read");
        let pipe = &pipes[&format];

        for &(eid, origin, cfg, tex_view) in items {
            if !cfg.enabled || cfg.count == 0 {
                continue;
            }
            let Some(em) = self.emitters.get(eid) else {
                continue;
            };
            let uniforms = Self::build_uniforms(
                origin,
                em.count,
                cfg,
                0.0,
                em.last_time,
                Some(camera_uniforms),
            );
            let render_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("zulvox-gp-rs-u"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });

            let rs_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-gp-rs-bg"),
                layout: &self.render_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: render_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: em.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-gp-rs"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(pipe);
            rpass.set_bind_group(0, &rs_bg, &[]);
            rpass.draw(0..6, 0..em.count);
        }
    }
}
