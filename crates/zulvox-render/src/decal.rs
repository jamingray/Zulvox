//! Depth-reconstructed oriented box projected decals for forward and deferred passes (`v2.3.0`).

use std::collections::HashMap;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::deferred::G_ALBEDO_METAL_FORMAT;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuDecalUniform {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub inv_model: [[f32; 4]; 4],
    /// `rgb = linear color`, `w = opacity`.
    pub color_opacity: [f32; 4],
    /// `x = cos_max_angle`, `y = use_tex (0/1)`, `z = metallic (-1 if unset)`, `w = roughness (-1 if unset)`.
    pub params: [f32; 4],
    /// `x = width`, `y = height`, `z = apply_tonemap (0/1)`, `w = 0`.
    pub screen_params: [f32; 4],
    /// `xyz = dir_to_sun`, `w = sun_intensity`.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb = sun_color`, `w = ambient_intensity`.
    pub sun_color_ambient: [f32; 4],
    /// `rgb = ambient_color`, `w = 0`.
    pub ambient_color: [f32; 4],
}

pub struct DecalDrawItem<'a> {
    pub uniform: GpuDecalUniform,
    pub albedo_view: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
}

const DECAL_SHADER_WGSL: &str = r#"
struct DecalUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    color_opacity: vec4<f32>,
    params: vec4<f32>,
    screen_params: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_ambient: vec4<f32>,
    ambient_color: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> du: DecalUniform;
@group(0) @binding(1)
var t_depth: texture_depth_2d;
@group(0) @binding(2)
var t_albedo: texture_2d<f32>;
@group(0) @binding(3)
var s_albedo: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
}

@vertex
fn vs_decal(in: VertexIn) -> VertexOut {
    let wp = du.model * vec4<f32>(in.pos, 1.0);
    var out: VertexOut;
    out.clip_pos = du.view_proj * wp;
    return out;
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = du.inv_view_proj * ndc;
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

struct DecalSample {
    albedo: vec3<f32>,
    alpha: f32,
    normal: vec3<f32>,
    valid: bool,
}

fn eval_decal(clip_pos: vec4<f32>) -> DecalSample {
    let dim = vec2<i32>(max(i32(du.screen_params.x), 1), max(i32(du.screen_params.y), 1));
    let coord = clamp(vec2<i32>(clip_pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
    let depth = textureLoad(t_depth, coord, 0);
    let sample_uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(dim);
    let world_pos = reconstruct_world_pos(sample_uv, depth);
    // Compute derivatives before any non-uniform discard/branch.
    let dx = dpdx(world_pos);
    let dy = dpdy(world_pos);
    let n_raw = cross(dx, dy);
    let n_len = length(n_raw);
    let face_n = select(vec3<f32>(0.0, 1.0, 0.0), n_raw / max(n_len, 1e-6), n_len > 1e-6);

    if (depth >= 0.99999) {
        return DecalSample(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), false);
    }
    let local_pos = (du.inv_model * vec4<f32>(world_pos, 1.0)).xyz;
    if (abs(local_pos.x) > 0.5 || abs(local_pos.y) > 0.5 || abs(local_pos.z) > 0.5) {
        return DecalSample(vec3<f32>(0.0), 0.0, face_n, false);
    }
    let decal_uv = vec2<f32>(local_pos.x + 0.5, 1.0 - (local_pos.z + 0.5));
    let tex = textureSampleLevel(t_albedo, s_albedo, decal_uv, 0.0);
    let use_tex = du.params.y;
    let rgb = mix(vec3<f32>(1.0), tex.rgb, use_tex) * du.color_opacity.rgb;
    let base_a = mix(1.0, tex.a, use_tex) * du.color_opacity.a;

    // Fade smoothly near box vertical bounds and grazing angles.
    let y_fade = clamp((0.5 - abs(local_pos.y)) / 0.12, 0.0, 1.0);
    let proj_axis = normalize((du.model * vec4<f32>(0.0, 1.0, 0.0, 0.0)).xyz);
    let n_align = abs(dot(face_n, proj_axis));
    let angle_fade = clamp((n_align - du.params.x) / max(1.0 - du.params.x, 0.08), 0.0, 1.0);
    let alpha = clamp(base_a * y_fade * angle_fade, 0.0, 1.0);
    return DecalSample(rgb, alpha, face_n, alpha > 0.005);
}

@fragment
fn fs_decal_deferred(in: VertexOut) -> @location(0) vec4<f32> {
    let s = eval_decal(in.clip_pos);
    if (!s.valid) {
        discard;
    }
    return vec4<f32>(s.albedo, s.alpha);
}

@fragment
fn fs_decal_forward(in: VertexOut) -> @location(0) vec4<f32> {
    let s = eval_decal(in.clip_pos);
    if (!s.valid) {
        discard;
    }
    let sun_dir = normalize(du.sun_dir_intensity.xyz);
    let ndotl = max(abs(dot(s.normal, sun_dir)), 0.15);
    let direct = du.sun_color_ambient.rgb * du.sun_dir_intensity.w * ndotl * 0.45;
    let amb = du.ambient_color.rgb * du.sun_color_ambient.w * 0.9;
    var lit = s.albedo * (direct + amb);
    if (du.screen_params.z > 0.5) {
        lit = aces_tonemap(lit);
    }
    return vec4<f32>(lit, s.alpha);
}
"#;

pub struct DecalPass {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    cube_vb: wgpu::Buffer,
    cube_ib: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    deferred_pipeline: wgpu::RenderPipeline,
    forward_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

impl DecalPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-decal-shader"),
            source: wgpu::ShaderSource::Wgsl(DECAL_SHADER_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-decal-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<GpuDecalUniform>() as u64
                        ),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-decal-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let cube = crate::geometry::build_builtin_mesh("builtin:box");
        let cube_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-decal-cube-vb"),
            contents: bytemuck::cast_slice(&cube.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let cube_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-decal-cube-ib"),
            contents: bytemuck::cast_slice(&cube.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-decal-uniform"),
            contents: bytemuck::bytes_of(&GpuDecalUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let deferred_pipeline = Self::make_pipeline(
            device,
            &pipeline_layout,
            &shader,
            "fs_decal_deferred",
            G_ALBEDO_METAL_FORMAT,
        );

        Self {
            shader,
            bgl,
            pipeline_layout,
            cube_vb,
            cube_ib,
            uniform_buf,
            deferred_pipeline,
            forward_pipelines: HashMap::new(),
        }
    }

    fn make_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        entry: &str,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-decal-pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_decal"),
                buffers: &[Some(crate::renderer::vertex_layout())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn ensure_forward_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if !self.forward_pipelines.contains_key(&format) {
            let p = Self::make_pipeline(
                device,
                &self.pipeline_layout,
                &self.shader,
                "fs_decal_forward",
                format,
            );
            self.forward_pipelines.insert(format, p);
        }
    }

    pub fn encode_deferred(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        g_albedo_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        decals: &[DecalDrawItem<'_>],
    ) {
        self.encode_inner(
            device,
            queue,
            encoder,
            &self.deferred_pipeline,
            g_albedo_view,
            depth_view,
            decals,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_forward(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        decals: &[DecalDrawItem<'_>],
    ) {
        let Some(pipe) = self.forward_pipelines.get(&format) else {
            return;
        };
        self.encode_inner(device, queue, encoder, pipe, color_view, depth_view, decals);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        decals: &[DecalDrawItem<'_>],
    ) {
        if decals.is_empty() {
            return;
        }
        // Each decal writes its uniform into a dedicated buffer slice so command recording never aliases.
        for d in decals {
            let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("zulvox-decal-u-slice"),
                contents: bytemuck::bytes_of(&d.uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-decal-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(d.albedo_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(d.sampler),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-decal-pass"),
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.set_vertex_buffer(0, self.cube_vb.slice(..));
            pass.set_index_buffer(self.cube_ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..36, 0, 0..1);
        }
        let _ = (&self.uniform_buf, queue);
    }
}
