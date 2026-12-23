//! Localized volumetric fog/mist fullscreen pass for 3D and 2D scenes (`v2.6.0`, `GAP-V1`).
//!
//! Rendered strictly from `FogVolumeComponent` outside `StateDigest`:
//! - In 3D: analytical ray-box / ray-sphere intersection clamped to `texture_depth_2d` scene depth
//!   with Beer-Lambert transmittance, edge falloff, optional height fade, and emissive scattering.
//! - In 2D: world-XY slab evaluation reconstructing plane coordinates at `z = 0` so sprites and
//!   tilemaps receive soft colored atmospheric mist without washing out SDR colors.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::{FogVolumeComponent, FogVolumeShape};
use zulvox_sim::EntityState;

use crate::geometry::parse_hex_color_linear;

pub const MAX_FOG_VOLUMES: usize = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuFogVolume {
    pub inv_model: [[f32; 4]; 4],
    /// `xyz = world center`, `w = sphere radius`.
    pub center_radius: [f32; 4],
    /// `xyz = box half-extents`, `w = shape (0.0 = box, 1.0 = sphere)`.
    pub extents_shape: [f32; 4],
    /// `rgb = linear scatter color`, `w = density`.
    pub color_density: [f32; 4],
    /// `rgb = linear emission tint`, `w = falloff`.
    pub emission_falloff: [f32; 4],
    /// `x = height_fade`, `y = priority`, `z/w = reserved`.
    pub height_fade_pad: [f32; 4],
}

impl Default for GpuFogVolume {
    fn default() -> Self {
        Self {
            inv_model: Mat4::IDENTITY.to_cols_array_2d(),
            center_radius: [0.0, 0.0, 0.0, 1.0],
            extents_shape: [1.0, 1.0, 1.0, 0.0],
            color_density: [0.6, 0.72, 0.85, 0.0],
            emission_falloff: [0.0, 0.0, 0.0, 0.35],
            height_fade_pad: [0.0; 4],
        }
    }
}

impl GpuFogVolume {
    pub fn from_component(ent: &EntityState, cfg: &FogVolumeComponent) -> Self {
        let wt = &ent.world_transform;
        let q = Quat::from_xyzw(
            wt.rotation[0],
            wt.rotation[1],
            wt.rotation[2],
            wt.rotation[3],
        );
        let rot = if q.length_squared() > 1e-8 {
            q.normalize()
        } else {
            Quat::IDENTITY
        };
        let center = Vec3::from_array(wt.position);
        // Apply entity scale to extents / radius via inverse rigid transform only so extents stay exact.
        let rigid = Mat4::from_rotation_translation(rot, center);
        let inv_model = rigid.inverse();
        let sc = Vec3::from_array(wt.scale).abs().max(Vec3::splat(1e-3));
        let extents = [
            (cfg.extents[0].abs() * sc.x).max(0.05),
            (cfg.extents[1].abs() * sc.y).max(0.05),
            (cfg.extents[2].abs() * sc.z).max(0.05),
        ];
        let max_s = sc.x.max(sc.y).max(sc.z);
        let radius = (cfg.radius.abs() * max_s).max(0.05);
        let shape = match cfg.shape {
            FogVolumeShape::Box => 0.0,
            FogVolumeShape::Sphere => 1.0,
        };
        let color = parse_hex_color_linear(&cfg.color);
        let emission = cfg
            .emission
            .as_deref()
            .map(parse_hex_color_linear)
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        Self {
            inv_model: inv_model.to_cols_array_2d(),
            center_radius: [center.x, center.y, center.z, radius],
            extents_shape: [extents[0], extents[1], extents[2], shape],
            color_density: [color[0], color[1], color[2], cfg.density.max(0.0)],
            emission_falloff: [
                emission[0],
                emission[1],
                emission[2],
                cfg.falloff.clamp(0.0, 1.0),
            ],
            height_fade_pad: [cfg.height_fade.max(0.0), cfg.priority as f32, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FogVolumeUniforms {
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    /// `x = width`, `y = height`, `z = is_2d (0/1)`, `w = count`.
    pub params: [f32; 4],
    /// `x = apply_tonemap (0/1)`, `y/z/w = reserved`.
    pub flags: [f32; 4],
    pub volumes: [GpuFogVolume; MAX_FOG_VOLUMES],
}

impl Default for FogVolumeUniforms {
    fn default() -> Self {
        Self {
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 0.0, 0.0, 1.0],
            params: [1280.0, 720.0, 0.0, 0.0],
            flags: [0.0; 4],
            volumes: [GpuFogVolume::default(); MAX_FOG_VOLUMES],
        }
    }
}

pub const FOG_VOLUME_WGSL: &str = r#"
struct GpuFogVolume {
    inv_model: mat4x4<f32>,
    center_radius: vec4<f32>,
    extents_shape: vec4<f32>,
    color_density: vec4<f32>,
    emission_falloff: vec4<f32>,
    height_fade_pad: vec4<f32>,
}

struct FogVolumeUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    params: vec4<f32>,
    flags: vec4<f32>,
    volumes: array<GpuFogVolume, 16>,
}

@group(0) @binding(0)
var<uniform> fu: FogVolumeUniforms;
@group(0) @binding(1)
var t_depth: texture_depth_2d;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fog(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.uv = vec2<f32>(x, y);
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = fu.inv_view_proj * ndc;
    let inv_w = select(1.0, 1.0 / wp.w, abs(wp.w) > 1e-6);
    return wp.xyz * inv_w;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn ray_box_interval(ro: vec3<f32>, rd: vec3<f32>, half_ext: vec3<f32>) -> vec2<f32> {
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let t1 = (-half_ext - ro) * inv_d;
    let t2 = (half_ext - ro) * inv_d;
    let tmin = min(t1, t2);
    let tmax = max(t1, t2);
    let enter = max(max(tmin.x, tmin.y), tmin.z);
    let exit = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(enter, exit);
}

fn ray_sphere_interval(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
    let b = dot(ro, rd);
    let c = dot(ro, ro) - radius * radius;
    let disc = b * b - c;
    if (disc <= 0.0) {
        return vec2<f32>(1.0, -1.0);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s);
}

@fragment
fn fs_fog(in: VsOut) -> @location(0) vec4<f32> {
    let dim = vec2<i32>(max(i32(fu.params.x), 1), max(i32(fu.params.y), 1));
    let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
    let depth = textureLoad(t_depth, coord, 0);
    let count = min(u32(fu.params.w + 0.5), 16u);
    if (count == 0u) {
        return vec4<f32>(0.0);
    }

    let is_2d = fu.params.z > 0.5;
    let ro = fu.camera_pos.xyz;
    let sample_uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(dim);

    let world_mid = reconstruct_world(sample_uv, 0.5);
    let world_hit = reconstruct_world(sample_uv, depth);
    let rd_vec = select(world_hit - ro, world_mid - ro, depth >= 0.99999);
    let rd_len = max(length(rd_vec), 1e-6);
    let rd = rd_vec / rd_len;
    let scene_dist = select(length(world_hit - ro), 200.0, depth >= 0.99999);
    let world_xy = reconstruct_world(sample_uv, 0.0);

    var trans = 1.0;
    var scatter = vec3<f32>(0.0);

    for (var i = 0u; i < count; i = i + 1u) {
        let v = fu.volumes[i];
        let density = v.color_density.w;
        if (density <= 1e-5) {
            continue;
        }
        let falloff = v.emission_falloff.w;
        let height_fade = v.height_fade_pad.x;
        let is_sphere = v.extents_shape.w > 0.5;
        let col = v.color_density.rgb + v.emission_falloff.rgb * 0.65;

        var optical_depth = 0.0;
        if (is_2d) {
            let lp = (v.inv_model * vec4<f32>(world_xy.x, world_xy.y, v.center_radius.z, 1.0)).xyz;
            var w = 0.0;
            if (is_sphere) {
                let r = max(v.center_radius.w, 1e-4);
                let dist_n = length(lp.xy) / r;
                if (dist_n < 1.0) {
                    w = pow(max(1.0 - dist_n, 0.0), 1.0 + falloff * 2.5);
                }
            } else {
                let ext = max(v.extents_shape.xy, vec2<f32>(1e-4));
                let an = abs(lp.xy) / ext;
                let edge = max(an.x, an.y);
                if (edge < 1.0) {
                    let soft = clamp((1.0 - edge) / max(falloff, 0.05), 0.0, 1.0);
                    w = soft * soft * (3.0 - 2.0 * soft);
                }
            }
            if (height_fade > 0.0) {
                let ext_y = select(v.extents_shape.y, v.center_radius.w, is_sphere);
                let h_norm = clamp((lp.y + ext_y) / max(2.0 * ext_y, 1e-4), 0.0, 1.0);
                w = w * clamp(1.0 - h_norm * height_fade, 0.0, 1.0);
            }
            optical_depth = density * w * 4.5;
        } else {
            let lro = (v.inv_model * vec4<f32>(ro, 1.0)).xyz;
            let lrd = normalize((v.inv_model * vec4<f32>(rd, 0.0)).xyz);
            var hit: vec2<f32>;
            if (is_sphere) {
                hit = ray_sphere_interval(lro, lrd, max(v.center_radius.w, 1e-4));
            } else {
                hit = ray_box_interval(lro, lrd, max(v.extents_shape.xyz, vec3<f32>(1e-4)));
            }
            let t0 = max(hit.x, 0.0);
            let t1 = min(hit.y, scene_dist);
            if (t1 <= t0) {
                continue;
            }
            let seg = t1 - t0;
            let mid = lro + lrd * (0.5 * (t0 + t1));
            var w = 1.0;
            if (is_sphere) {
                let r_n = clamp(length(mid) / max(v.center_radius.w, 1e-4), 0.0, 1.0);
                w = pow(max(1.0 - r_n, 0.0), 0.65 + falloff * 2.2);
            } else {
                let an = abs(mid) / max(v.extents_shape.xyz, vec3<f32>(1e-4));
                let edge = max(max(an.x, an.y), an.z);
                let soft = clamp((1.0 - edge) / max(falloff, 0.05), 0.0, 1.0);
                w = soft * soft * (3.0 - 2.0 * soft);
            }
            if (height_fade > 0.0) {
                let ext_y = select(v.extents_shape.y, v.center_radius.w, is_sphere);
                let h_norm = clamp((mid.y + ext_y) / max(2.0 * ext_y, 1e-4), 0.0, 1.0);
                w = w * clamp(1.0 - h_norm * height_fade, 0.0, 1.0);
            }
            optical_depth = density * seg * w;
        }

        let step_t = exp(-optical_depth);
        let contrib = 1.0 - step_t;
        scatter = scatter + trans * col * contrib;
        trans = trans * step_t;
    }

    let alpha = clamp(1.0 - trans, 0.0, 1.0);
    if (alpha <= 0.002) {
        return vec4<f32>(0.0);
    }
    var rgb = scatter / max(alpha, 1e-4);
    if (fu.flags.x > 0.5) {
        rgb = aces_tonemap(rgb);
    }
    return vec4<f32>(rgb, alpha);
}
"#;

pub struct FogVolumePass {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    uniform_buf: wgpu::Buffer,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

impl FogVolumePass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-fog-volume-shader"),
            source: wgpu::ShaderSource::Wgsl(FOG_VOLUME_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-fog-volume-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-fog-volume-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-fog-volume-uniforms"),
            contents: bytemuck::bytes_of(&FogVolumeUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            shader,
            bgl,
            pipeline_layout,
            uniform_buf,
            pipelines: HashMap::new(),
        }
    }

    pub fn ensure_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-fog-volume-pipeline"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_fog"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs_fog"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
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
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(format, pipe);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        uniforms: &FogVolumeUniforms,
    ) {
        let count = uniforms.params[3].round() as usize;
        if count == 0 {
            return;
        }
        let Some(pipe) = self.pipelines.get(&format) else {
            return;
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-fog-volume-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-fog-volume-pass"),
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
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
