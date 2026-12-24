//! 4-layer PBR terrain splatting & triplanar cliff projection pass (`v3.3.0`, `GAP-R6`).
//!
//! Strictly presentation-only (outside `StateDigest`).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;
use zulvox_contract::TerrainComponent;
use zulvox_terrain::parse_hex_rgba_linear;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TerrainSplatVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub splat_weights: [f32; 4],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TerrainSplatUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub normal_mat: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub sun_dir_intensity: [f32; 4],
    pub sun_color: [f32; 4],
    pub ambient_color_intensity: [f32; 4],
    pub fog_color_density: [f32; 4],
    pub layer_colors: [[f32; 4]; 4],
    /// `[roughness, metallic, uv_scale, has_albedo]`
    pub layer_params: [[f32; 4]; 4],
    /// `[triplanar_enabled, cos_slope_threshold, sharpness, has_normal]`
    pub triplanar_params: [f32; 4],
}

const TERRAIN_SPLAT_WGSL: &str = r#"
struct TerrainSplatUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_color_intensity: vec4<f32>,
    fog_color_density: vec4<f32>,
    layer_colors: array<vec4<f32>, 4>,
    layer_params: array<vec4<f32>, 4>,
    triplanar_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u: TerrainSplatUniforms;
@group(0) @binding(1)
var t_alb0: texture_2d<f32>;
@group(0) @binding(2)
var t_alb1: texture_2d<f32>;
@group(0) @binding(3)
var t_alb2: texture_2d<f32>;
@group(0) @binding(4)
var t_alb3: texture_2d<f32>;
@group(0) @binding(5)
var s_lin: sampler;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) weights: vec4<f32>,
    @location(4) color: vec4<f32>,
}

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) weights: vec4<f32>,
    @location(4) color: vec4<f32>,
}

@vertex
fn vs_main(in: VertIn) -> VertOut {
    let wp = u.model * vec4<f32>(in.pos, 1.0);
    let wn = normalize((u.normal_mat * vec4<f32>(in.normal, 0.0)).xyz);
    var out: VertOut;
    out.clip_pos = u.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = wn;
    out.uv = in.uv;
    out.weights = in.weights;
    out.color = in.color;
    return out;
}

fn sample_layer_tex(tex: texture_2d<f32>, wp: vec3<f32>, wn: vec3<f32>, uv: vec2<f32>, uv_scale: f32, has_tex: f32) -> vec3<f32> {
    if (has_tex < 0.5) {
        return vec3<f32>(1.0);
    }
    let planar = textureSampleLevel(tex, s_lin, uv * uv_scale, 0.0).rgb;
    if (u.triplanar_params.x < 0.5 || abs(wn.y) >= u.triplanar_params.y) {
        return planar;
    }
    let sharpness = max(u.triplanar_params.z, 1.0);
    var blend = pow(abs(wn), vec3<f32>(sharpness));
    blend = blend / max(blend.x + blend.y + blend.z, 1e-4);
    let sx = textureSampleLevel(tex, s_lin, wp.zy * (uv_scale * 0.1), 0.0).rgb;
    let sy = textureSampleLevel(tex, s_lin, wp.xz * (uv_scale * 0.1), 0.0).rgb;
    let sz = textureSampleLevel(tex, s_lin, wp.xy * (uv_scale * 0.1), 0.0).rgb;
    let tri = sx * blend.x + sy * blend.y + sz * blend.z;
    let k = smoothstep(u.triplanar_params.y, max(u.triplanar_params.y - 0.18, 0.0), abs(wn.y));
    return mix(planar, tri, k);
}

fn shade_common(in: VertOut) -> vec3<f32> {
    let wn = normalize(in.world_normal);
    let wsum = max(in.weights.x + in.weights.y + in.weights.z + in.weights.w, 1e-4);
    let w = in.weights / wsum;

    let c0 = u.layer_colors[0].rgb * sample_layer_tex(t_alb0, in.world_pos, wn, in.uv, u.layer_params[0].z, u.layer_params[0].w);
    let c1 = u.layer_colors[1].rgb * sample_layer_tex(t_alb1, in.world_pos, wn, in.uv, u.layer_params[1].z, u.layer_params[1].w);
    let c2 = u.layer_colors[2].rgb * sample_layer_tex(t_alb2, in.world_pos, wn, in.uv, u.layer_params[2].z, u.layer_params[2].w);
    let c3 = u.layer_colors[3].rgb * sample_layer_tex(t_alb3, in.world_pos, wn, in.uv, u.layer_params[3].z, u.layer_params[3].w);

    // Subtle procedural rock banding on steep triplanar cliffs so relief reads sharply without external maps.
    let cliff_mask = select(0.0, smoothstep(u.triplanar_params.y, max(u.triplanar_params.y - 0.25, 0.0), abs(wn.y)), u.triplanar_params.x > 0.5);
    let strata = 0.88 + 0.12 * sin(in.world_pos.y * 5.2 + sin(in.world_pos.x * 0.7) * 0.8);
    let albedo = (c0 * w.x + c1 * w.y + c2 * w.z + c3 * w.w) * mix(1.0, strata, cliff_mask * 0.75);

    let rough = clamp(dot(vec4<f32>(u.layer_params[0].x, u.layer_params[1].x, u.layer_params[2].x, u.layer_params[3].x), w), 0.05, 1.0);
    let sun_l = normalize(-u.sun_dir_intensity.xyz);
    let ndotl = max(dot(wn, sun_l), 0.0);
    let v_dir = normalize(u.cam_pos.xyz - in.world_pos);
    let h_dir = normalize(sun_l + v_dir);
    let spec_pow = mix(128.0, 8.0, rough);
    let spec = pow(max(dot(wn, h_dir), 0.0), spec_pow) * (1.0 - rough) * 0.35;

    let hemi = 0.5 + 0.5 * wn.y;
    let ambient = u.ambient_color_intensity.rgb * u.ambient_color_intensity.w * mix(0.65, 1.1, hemi);
    var lit = albedo * (ambient + u.sun_color.rgb * u.sun_dir_intensity.w * ndotl) + u.sun_color.rgb * spec;

    let dist = length(u.cam_pos.xyz - in.world_pos);
    let fog_f = clamp(1.0 - exp(-u.fog_color_density.w * dist), 0.0, 1.0);
    lit = mix(lit, u.fog_color_density.rgb, fog_f);
    return max(lit, vec3<f32>(0.0));
}

struct HdrOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
}

@fragment
fn fs_hdr(in: VertOut) -> HdrOut {
    let lit = shade_common(in);
    let wn = normalize(in.world_normal);
    var out: HdrOut;
    out.color = vec4<f32>(lit, 1.0);
    out.normal_rough = vec4<f32>(wn * 0.5 + vec3<f32>(0.5), 0.85);
    return out;
}

@fragment
fn fs_sdr(in: VertOut) -> @location(0) vec4<f32> {
    let lit = shade_common(in);
    let tm = (lit * (2.51 * lit + vec3<f32>(0.03))) / (lit * (2.43 * lit + vec3<f32>(0.59)) + vec3<f32>(0.14));
    return vec4<f32>(clamp(tm, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

pub struct TerrainSplatMeshGpu {
    pub vbuf: wgpu::Buffer,
    pub ibuf: wgpu::Buffer,
    pub index_count: u32,
}

pub struct TerrainSplatPass {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    pipelines: HashMap<(wgpu::TextureFormat, bool), wgpu::RenderPipeline>,
    meshes: HashMap<String, TerrainSplatMeshGpu>,
    last_scene_gen: u64,
}

impl TerrainSplatPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-terrain-splat-wgsl"),
            source: wgpu::ShaderSource::Wgsl(TERRAIN_SPLAT_WGSL.into()),
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-terrain-splat-bgl"),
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
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-terrain-splat-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-terrain-splat-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Self {
            shader,
            bgl,
            layout,
            sampler,
            pipelines: HashMap::new(),
            meshes: HashMap::new(),
            last_scene_gen: u64::MAX,
        }
    }

    pub fn clear_for_scene_gen(&mut self, scene_gen: u64) {
        if self.last_scene_gen != scene_gen {
            self.meshes.clear();
            self.last_scene_gen = scene_gen;
        }
    }

    pub fn has_mesh(&self, key: &str) -> bool {
        self.meshes.contains_key(key)
    }

    pub fn insert_mesh(
        &mut self,
        device: &wgpu::Device,
        key: String,
        verts: &[TerrainSplatVertex],
        indices: &[u32],
    ) {
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-tsplat-vb"),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-tsplat-ib"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        self.meshes.insert(
            key,
            TerrainSplatMeshGpu {
                vbuf,
                ibuf,
                index_count: indices.len() as u32,
            },
        );
    }

    pub fn build_uniforms(
        view_proj: Mat4,
        model: Mat4,
        cam_pos: [f32; 3],
        sun_dir: [f32; 3],
        sun_color: [f32; 3],
        sun_intensity: f32,
        ambient_color: [f32; 3],
        ambient_intensity: f32,
        fog_color: [f32; 3],
        fog_density: f32,
        tc: &TerrainComponent,
        has_tex: [bool; 4],
    ) -> TerrainSplatUniforms {
        let layer_colors = std::array::from_fn(|i| {
            tc.splat_layers
                .get(i)
                .and_then(|l| parse_hex_rgba_linear(&l.color))
                .unwrap_or(match i {
                    0 => [0.22, 0.38, 0.14, 1.0],
                    1 => [0.35, 0.38, 0.44, 1.0],
                    2 => [0.72, 0.74, 0.78, 1.0],
                    _ => [0.46, 0.36, 0.24, 1.0],
                })
        });
        let layer_params = std::array::from_fn(|i| {
            if let Some(l) = tc.splat_layers.get(i) {
                [
                    l.roughness,
                    l.metallic,
                    l.uv_scale.max(0.1),
                    if has_tex[i] { 1.0 } else { 0.0 },
                ]
            } else {
                [0.85, 0.04, 6.0, 0.0]
            }
        });
        let cos_thresh = tc
            .triplanar_slope_threshold_deg
            .clamp(0.0, 90.0)
            .to_radians()
            .cos();
        TerrainSplatUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            model: model.to_cols_array_2d(),
            normal_mat: model.inverse().transpose().to_cols_array_2d(),
            cam_pos: [cam_pos[0], cam_pos[1], cam_pos[2], 1.0],
            sun_dir_intensity: [sun_dir[0], sun_dir[1], sun_dir[2], sun_intensity],
            sun_color: [sun_color[0], sun_color[1], sun_color[2], 1.0],
            ambient_color_intensity: [
                ambient_color[0],
                ambient_color[1],
                ambient_color[2],
                ambient_intensity,
            ],
            fog_color_density: [fog_color[0], fog_color[1], fog_color[2], fog_density],
            layer_colors,
            layer_params,
            triplanar_params: [
                if tc.triplanar_enabled { 1.0 } else { 0.0 },
                cos_thresh,
                4.0,
                0.0,
            ],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_all(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        normal_rough_view: Option<&wgpu::TextureView>,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        draws: &[(String, TerrainSplatUniforms, [&wgpu::TextureView; 4])],
    ) {
        if draws.is_empty() {
            return;
        }
        let is_hdr = normal_rough_view.is_some();
        let pipe = self.pipelines.entry((format, is_hdr)).or_insert_with(|| {
            let targets_hdr = [
                Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ];
            let targets_sdr = [Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("zulvox-terrain-splat-pipe"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<TerrainSplatVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 12,
                                shader_location: 1,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 24,
                                shader_location: 2,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 32,
                                shader_location: 3,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 48,
                                shader_location: 4,
                            },
                        ],
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: -2,
                        slope_scale: -1.0,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some(if is_hdr { "fs_hdr" } else { "fs_sdr" }),
                    targets: if is_hdr { &targets_hdr } else { &targets_sdr },
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        });

        let bgs: Vec<wgpu::BindGroup> = draws
            .iter()
            .map(|(_, uniforms, views)| {
                let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("zulvox-tsplat-u"),
                    contents: bytemuck::bytes_of(uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("zulvox-tsplat-bg"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(views[0]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(views[1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(views[2]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(views[3]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                })
            })
            .collect();

        let color_att_hdr = [
            Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: normal_rough_view.unwrap_or(color_view),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            }),
        ];
        let color_att_sdr = [Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })];
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-terrain-splat-pass"),
            color_attachments: if is_hdr {
                &color_att_hdr
            } else {
                &color_att_sdr
            },
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(pipe);
        for (i, (key, _, _)) in draws.iter().enumerate() {
            let Some(gm) = self.meshes.get(key) else {
                continue;
            };
            rpass.set_bind_group(0, &bgs[i], &[]);
            rpass.set_vertex_buffer(0, gm.vbuf.slice(..));
            rpass.set_index_buffer(gm.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..gm.index_count, 0, 0..1);
        }
    }
}
