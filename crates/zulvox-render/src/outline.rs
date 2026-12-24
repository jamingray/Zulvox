//! Silhouette outline mask & 8-direction ring composite pass (`v3.3.0`, strictly outside `StateDigest`).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct OutlineDrawUniform {
    pub mvp: [[f32; 4]; 4],
    /// `r, g, b, width_px / 16.0`
    pub color_width: [f32; 4],
}

const OUTLINE_MASK_WGSL: &str = r#"
struct OutlineDrawUniform {
    mvp: mat4x4<f32>,
    color_width: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u: OutlineDrawUniform;
@group(0) @binding(1)
var t_alpha: texture_2d<f32>;
@group(0) @binding(2)
var s_mask: sampler;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
}

struct MaskOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_mask(in: VertIn) -> MaskOut {
    var out: MaskOut;
    out.clip_pos = u.mvp * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_mask(in: MaskOut) -> @location(0) vec4<f32> {
    let a = textureSampleLevel(t_alpha, s_mask, in.uv, 0.0).a;
    if (a < 0.25) {
        discard;
    }
    return u.color_width;
}
"#;

const OUTLINE_COMPOSITE_WGSL: &str = r#"
@group(0) @binding(0)
var t_mask: texture_2d<f32>;
@group(0) @binding(1)
var s_lin: sampler;

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> FsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[idx];
    var out: FsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_main(in: FsOut) -> @location(0) vec4<f32> {
    let center = textureSampleLevel(t_mask, s_lin, in.uv, 0.0);
    if (center.a > 0.005) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let dims = vec2<f32>(textureDimensions(t_mask));
    let inv = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
    var dirs = array<vec2<f32>, 8>(
        vec2<f32>( 1.0,  0.0),
        vec2<f32>(-1.0,  0.0),
        vec2<f32>( 0.0,  1.0),
        vec2<f32>( 0.0, -1.0),
        vec2<f32>( 0.707,  0.707),
        vec2<f32>(-0.707,  0.707),
        vec2<f32>( 0.707, -0.707),
        vec2<f32>(-0.707, -0.707),
    );
    var hit_col = vec3<f32>(0.0);
    var hit_a = 0.0;
    for (var step_i = 1; step_i <= 4; step_i = step_i + 1) {
        let radius_px = f32(step_i);
        for (var d = 0; d < 8; d = d + 1) {
            let s = textureSampleLevel(t_mask, s_lin, clamp(in.uv + dirs[d] * inv * radius_px, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);
            if (s.a > 0.005 && radius_px <= s.a * 16.0 + 0.5) {
                hit_col = s.rgb;
                hit_a = 1.0;
            }
        }
        if (hit_a > 0.5) {
            break;
        }
    }
    return vec4<f32>(hit_col, hit_a);
}
"#;

pub struct OutlinePass {
    mask_bgl: wgpu::BindGroupLayout,
    mask_pipeline: wgpu::RenderPipeline,
    comp_shader: wgpu::ShaderModule,
    comp_bgl: wgpu::BindGroupLayout,
    comp_layout: wgpu::PipelineLayout,
    comp_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    sampler: wgpu::Sampler,
    mask_tex: Option<(u32, u32, wgpu::Texture, wgpu::TextureView)>,
}

impl OutlinePass {
    pub fn new(device: &wgpu::Device) -> Self {
        let mask_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-outline-mask-wgsl"),
            source: wgpu::ShaderSource::Wgsl(OUTLINE_MASK_WGSL.into()),
        });
        let mask_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-outline-mask-bgl"),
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
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let mask_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-outline-mask-layout"),
            bind_group_layouts: &[Some(&mask_bgl)],
            immediate_size: 0,
        });
        let mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-outline-mask-pipe"),
            layout: Some(&mask_layout),
            vertex: wgpu::VertexState {
                module: &mask_shader,
                entry_point: Some("vs_mask"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<crate::geometry::Vertex3D>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 24,
                            shader_location: 1,
                        },
                    ],
                })],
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
                module: &mask_shader,
                entry_point: Some("fs_mask"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-outline-comp-wgsl"),
            source: wgpu::ShaderSource::Wgsl(OUTLINE_COMPOSITE_WGSL.into()),
        });
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-outline-comp-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let comp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-outline-comp-layout"),
            bind_group_layouts: &[Some(&comp_bgl)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-outline-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        Self {
            mask_bgl,
            mask_pipeline,
            comp_shader,
            comp_bgl,
            comp_layout,
            comp_pipelines: HashMap::new(),
            sampler,
            mask_tex: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode<'a>(
        &'a mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        draws: &[(
            OutlineDrawUniform,
            &'a wgpu::Buffer,
            &'a wgpu::Buffer,
            u32,
            &'a wgpu::TextureView,
        )],
    ) {
        if draws.is_empty() {
            return;
        }
        let need_alloc =
            !matches!(&self.mask_tex, Some((w, h, _, _)) if *w == width && *h == height);
        if need_alloc {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-outline-mask"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.mask_tex = Some((width, height, tex, view));
        }
        let (_, _, _, mask_view) = self.mask_tex.as_ref().unwrap();
        let bgs: Vec<wgpu::BindGroup> = draws
            .iter()
            .map(|(u, _, _, _, tex_view)| {
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("zulvox-outline-u"),
                    contents: bytemuck::bytes_of(u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("zulvox-outline-mask-bg"),
                    layout: &self.mask_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(tex_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                })
            })
            .collect();
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-outline-mask-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: mask_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.mask_pipeline);
            for (i, (_, vbuf, ibuf, icount, _)) in draws.iter().enumerate() {
                rpass.set_bind_group(0, &bgs[i], &[]);
                rpass.set_vertex_buffer(0, vbuf.slice(..));
                rpass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..*icount, 0, 0..1);
            }
        }
        let comp_pipe = self.comp_pipelines.entry(format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("zulvox-outline-comp-pipe"),
                layout: Some(&self.comp_layout),
                vertex: wgpu::VertexState {
                    module: &self.comp_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.comp_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-outline-comp-bg"),
            layout: &self.comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-outline-comp-pass"),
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
        rpass.set_pipeline(comp_pipe);
        rpass.set_bind_group(0, &comp_bg, &[]);
        rpass.draw(0..3, 0..1);
    }
}
