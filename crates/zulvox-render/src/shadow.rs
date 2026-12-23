use std::f32::consts::FRAC_PI_2;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::ShadowConfig;

use crate::camera::ResolvedCamera;
use crate::ibl::IblResources;

pub const SHADOW_LAYER_COUNT: u32 = 11;
pub const SHADOW_LAYER_CSM_START: usize = 0;
pub const SHADOW_LAYER_SPOT_START: usize = 3;
pub const SHADOW_LAYER_POINT_START: usize = 5;
pub const SHADOW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MIN_SHADOW_RESOLUTION: u32 = 128;
const MAX_SHADOW_RESOLUTION: u32 = 2048;

pub const SHADOW_SHADER_WGSL: &str = r#"
struct ShadowPassUniform {
    view_proj: mat4x4<f32>,
}

struct DrawUniform {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_flags: vec4<f32>,
    entity_id_pad: vec4<u32>,
    custom_params: array<vec4<f32>, 4>,
    emissive_factor: vec4<f32>,
    map_flags: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> pass_u: ShadowPassUniform;

@group(1) @binding(0)
var<storage, read> draws: array<DrawUniform>;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

@vertex
fn vs_shadow(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> @builtin(position) vec4<f32> {
    let d = draws[instance_idx];
    let wp = d.model * vec4<f32>(in.pos, 1.0);
    return pass_u.view_proj * wp;
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShadowPassSlice {
    pub view_proj: [[f32; 4]; 4],
    pub _pad: [u8; 192],
}

const _: () = assert!(std::mem::size_of::<ShadowPassSlice>() == 256);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShadowUniforms {
    /// `0..192`: 3 directional CSM cascade matrices.
    pub csm_view_proj: [[[f32; 4]; 4]; 3],
    /// `192..208`: `xyz` = view-space split distances, `w` = `max_distance`.
    pub csm_splits: [f32; 4],
    /// `208..336`: up to 2 perspective spot-light shadow matrices.
    pub spot_view_proj: [[[f32; 4]; 4]; 2],
    /// `336..368`: per-spot metadata (`x = enabled`, `y = light_index`, `z = bias`, `w = strength`).
    pub spot_meta: [[f32; 4]; 2],
    /// `368..752`: 6 point-light cubemap face matrices (`+X, -X, +Y, -Y, +Z, -Z`).
    pub point_view_proj: [[[f32; 4]; 4]; 6],
    /// `752..768`: point-light metadata (`x = enabled`, `y = light_index`, `z = bias`, `w = strength`).
    pub point_meta: [f32; 4],
    /// `768..784`: `xyz` = point light world position, `w` = range.
    pub point_pos_range: [f32; 4],
    /// `784..800`: `x = cascade_count (0..=3)`, `y = resolution`, `z = bias`, `w = normal_bias`.
    pub dir_meta: [f32; 4],
    /// `800..816`: `x = strength`, `y = texel_step`, `z = softness`, `w = 0`.
    pub dir_extra: [f32; 4],
    /// `816..832`: `x = ibl_intensity`, `y = max_prefilter_lod`, `z = cos(rotation_rad)`, `w = sin(rotation_rad)`.
    pub ibl_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ShadowUniforms>() == 832);

pub(crate) struct ShadowDraw<'a> {
    pub draw_idx: u32,
    pub vb: &'a wgpu::Buffer,
    pub ib: &'a wgpu::Buffer,
    pub first_index: u32,
    pub index_count: u32,
    pub world_aabb: Option<([f32; 3], [f32; 3])>,
}

pub struct ShadowResources {
    pub resolution: u32,
    pub generation: u64,
    _shadow_tex: wgpu::Texture,
    shadow_array_view: wgpu::TextureView,
    layer_views: [wgpu::TextureView; SHADOW_LAYER_COUNT as usize],
    shadow_sampler: wgpu::Sampler,
    shadow_pass_buf: wgpu::Buffer,
    shadow_pass_bg: wgpu::BindGroup,
    shadow_uniform_buf: wgpu::Buffer,
    pub shadow_bgl: wgpu::BindGroupLayout,
    shadow_pipeline: wgpu::RenderPipeline,
    initialized: bool,
}

impl ShadowResources {
    pub fn new(
        device: &wgpu::Device,
        draws_bgl: &wgpu::BindGroupLayout,
        vertex_layout: wgpu::VertexBufferLayout<'static>,
        initial_resolution: u32,
    ) -> Self {
        let resolution = initial_resolution.clamp(MIN_SHADOW_RESOLUTION, MAX_SHADOW_RESOLUTION);
        let shadow_pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-shadow-pass-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(64),
                },
                count: None,
            }],
        });
        let init_slices = [ShadowPassSlice::zeroed(); SHADOW_LAYER_COUNT as usize];
        let shadow_pass_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-shadow-pass-ubo"),
            contents: bytemuck::cast_slice(&init_slices),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let shadow_pass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-shadow-pass-bg"),
            layout: &shadow_pass_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &shadow_pass_buf,
                    offset: 0,
                    size: NonZeroU64::new(64),
                }),
            }],
        });

        let init_shadow_u = ShadowUniforms::zeroed();
        let shadow_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-shadow-uniforms"),
            contents: bytemuck::bytes_of(&init_shadow_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-shadow-ibl-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<ShadowUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<crate::probes::ProbeUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::CubeArray,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::CubeArray,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..wgpu::SamplerDescriptor::default()
        });
        let (shadow_tex, shadow_array_view, layer_views) = create_shadow_target(device, resolution);

        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_SHADER_WGSL.into()),
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-shadow-layout"),
            bind_group_layouts: &[Some(&shadow_pass_bgl), Some(draws_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-shadow-pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(vertex_layout)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        Self {
            resolution,
            generation: 1,
            _shadow_tex: shadow_tex,
            shadow_array_view,
            layer_views,
            shadow_sampler,
            shadow_pass_buf,
            shadow_pass_bg,
            shadow_uniform_buf,
            shadow_bgl,
            shadow_pipeline,
            initialized: false,
        }
    }

    /// Builds the 10-binding `@group(3)` bind group pairing shadow maps, global IBL, and reflection probes.
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        ibl: &IblResources,
        probes: &crate::probes::ReflectionProbeManager,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-shadow-ibl-bg"),
            layout: &self.shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.shadow_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ibl.irradiance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&ibl.prefilter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&ibl.brdf_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&ibl.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: probes.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&probes.irradiance_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&probes.prefilter_array_view),
                },
            ],
        })
    }

    pub fn ensure_resolution(&mut self, device: &wgpu::Device, resolution: u32) {
        let target_res = resolution.clamp(MIN_SHADOW_RESOLUTION, MAX_SHADOW_RESOLUTION);
        if self.resolution == target_res {
            return;
        }
        let (shadow_tex, shadow_array_view, layer_views) = create_shadow_target(device, target_res);
        self._shadow_tex = shadow_tex;
        self.shadow_array_view = shadow_array_view;
        self.layer_views = layer_views;
        self.resolution = target_res;
        self.generation += 1;
        self.initialized = false;
    }

    pub fn upload_uniforms(&self, queue: &wgpu::Queue, uniforms: &ShadowUniforms) {
        queue.write_buffer(&self.shadow_uniform_buf, 0, bytemuck::bytes_of(uniforms));
    }

    /// Ensures all 11 depth array layers are cleared at least once on DX12 before sampling.
    pub fn ensure_initialized(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.initialized {
            return;
        }
        for (i, view) in self.layer_views.iter().enumerate() {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(match i {
                    0..=2 => "zulvox-shadow-init-csm",
                    3..=4 => "zulvox-shadow-init-spot",
                    _ => "zulvox-shadow-init-point",
                }),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.initialized = true;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_shadow_passes(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        draws_bg: &wgpu::BindGroup,
        slices: &[ShadowPassSlice; SHADOW_LAYER_COUNT as usize],
        active_layers: &[bool; SHADOW_LAYER_COUNT as usize],
        casters: &[ShadowDraw<'_>],
    ) {
        // Upload all 11 per-layer view_proj slices in a single buffer write so every pass in this
        // command encoder reads its own aligned 256-byte offset hazard-free.
        queue.write_buffer(&self.shadow_pass_buf, 0, bytemuck::cast_slice(slices));

        for (layer_idx, view) in self.layer_views.iter().enumerate() {
            if !active_layers[layer_idx] {
                if !self.initialized {
                    let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("zulvox-shadow-clear-inactive"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                }
                continue;
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-shadow-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let dyn_offset = (layer_idx * std::mem::size_of::<ShadowPassSlice>()) as u32;
            let layer_planes = crate::virtual_geo::extract_frustum_planes(
                Mat4::from_cols_array_2d(&slices[layer_idx].view_proj),
            );
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.shadow_pass_bg, &[dyn_offset]);
            pass.set_bind_group(1, draws_bg, &[]);
            for caster in casters {
                if let Some((bmin, bmax)) = caster.world_aabb
                    && !crate::virtual_geo::aabb_in_frustum(bmin, bmax, &layer_planes)
                {
                    continue;
                }
                pass.set_vertex_buffer(0, caster.vb.slice(..));
                pass.set_index_buffer(caster.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(
                    caster.first_index..(caster.first_index + caster.index_count),
                    0,
                    caster.draw_idx..(caster.draw_idx + 1),
                );
            }
        }
        self.initialized = true;
    }
}

fn create_shadow_target(
    device: &wgpu::Device,
    resolution: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    [wgpu::TextureView; SHADOW_LAYER_COUNT as usize],
) {
    let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("zulvox-shadow-array"),
        size: wgpu::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: SHADOW_LAYER_COUNT,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SHADOW_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let shadow_array_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("zulvox-shadow-array-view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(SHADOW_LAYER_COUNT),
        ..wgpu::TextureViewDescriptor::default()
    });
    let layer_views = std::array::from_fn(|i| {
        shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("zulvox-shadow-layer-view"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: i as u32,
            array_layer_count: Some(1),
            ..wgpu::TextureViewDescriptor::default()
        })
    });
    (shadow_tex, shadow_array_view, layer_views)
}

/// Computes a right-handed `[0, 1]` orthographic light view-projection matrix snapped to
/// the shadow-map texel grid so shadows stay rock-solid without swimming during camera motion.
pub fn compute_light_view_proj(
    light_dir: Vec3,
    focus_center: Vec3,
    ortho_extent: f32,
    resolution: u32,
) -> Mat4 {
    let dir = light_dir.normalize_or(Vec3::new(-0.35, -0.85, -0.45).normalize());
    let up = if dir.dot(Vec3::Y).abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let extent = ortho_extent.max(2.0);
    let half = extent * 0.5;
    let depth_span = (extent * 3.0).max(60.0);
    let dist = depth_span * 0.5;
    let res = resolution.max(1) as f32;
    let texel_size = extent / res;

    let light_rot = glam::camera::rh::view::look_at_mat4(-dir, Vec3::ZERO, up);
    let center_ls = light_rot.transform_point3(focus_center);
    let snapped_ls = Vec3::new(
        (center_ls.x / texel_size).round() * texel_size,
        (center_ls.y / texel_size).round() * texel_size,
        center_ls.z,
    );
    let snapped_world = light_rot.inverse().transform_point3(snapped_ls);

    let view = glam::camera::rh::view::look_at_mat4(snapped_world - dir * dist, snapped_world, up);
    let proj =
        glam::camera::rh::proj::directx::orthographic(-half, half, -half, half, 0.0, depth_span);
    proj * view
}

/// Computes PSSM cascaded shadow map matrices (up to 3 cascades) and view-space split distances.
/// Each cascade is fitted to its frustum slice bounding sphere and snapped to light-space texels.
pub fn compute_csm_cascades(
    cam: &ResolvedCamera,
    light_dir: Vec3,
    shadow_cfg: &ShadowConfig,
    resolution: u32,
) -> ([Mat4; 3], [f32; 4], u32) {
    let dir = light_dir.normalize_or(Vec3::new(-0.35, -0.85, -0.45).normalize());
    let up_l = if dir.dot(Vec3::Y).abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let cascade_count = shadow_cfg.cascades.clamp(1, 3);
    let near = cam.basis.near.max(0.05);
    let max_dist = shadow_cfg.max_distance.max(near + 2.0);
    let lambda = shadow_cfg.cascade_lambda.clamp(0.0, 1.0);

    let mut splits = [max_dist; 3];
    for (i, split) in splits.iter_mut().enumerate().take(cascade_count as usize) {
        let p = (i + 1) as f32 / cascade_count as f32;
        let log_s = near * (max_dist / near).powf(p);
        let lin_s = near + (max_dist - near) * p;
        *split = lambda * log_s + (1.0 - lambda) * lin_s;
    }

    let eye = Vec3::from_array(cam.basis.eye);
    let fwd = cam.forward.normalize_or(Vec3::NEG_Z);
    let up_hint = Vec3::from_array(cam.basis.up).normalize_or(Vec3::Y);
    let right = fwd.cross(up_hint).normalize_or(Vec3::X);
    let up = right.cross(fwd).normalize_or(Vec3::Y);
    let aspect = (cam.proj.y_axis.y / cam.proj.x_axis.x.abs().max(1e-5))
        .abs()
        .max(0.1);
    let is_ortho = cam.basis.projection == "orthographic";
    let tan_half_h = (cam.basis.fov_deg.to_radians() * 0.5).tan();
    let tan_half_w = tan_half_h * aspect;
    let ortho_hh = cam.basis.ortho_size * 0.5;
    let ortho_hw = ortho_hh * aspect;

    let res = resolution.max(1) as f32;
    let light_rot = glam::camera::rh::view::look_at_mat4(-dir, Vec3::ZERO, up_l);
    let light_rot_inv = light_rot.inverse();

    let mut matrices = [Mat4::IDENTITY; 3];
    let mut prev_dist = near;
    for c in 0..3usize {
        if c >= cascade_count as usize {
            matrices[c] = matrices[c.saturating_sub(1)];
            continue;
        }
        let curr_dist = splits[c].max(prev_dist + 0.5);
        let (nh, nw, fh, fw) = if is_ortho {
            (ortho_hh, ortho_hw, ortho_hh, ortho_hw)
        } else {
            (
                prev_dist * tan_half_h,
                prev_dist * tan_half_w,
                curr_dist * tan_half_h,
                curr_dist * tan_half_w,
            )
        };
        let nc = eye + fwd * prev_dist;
        let fc = eye + fwd * curr_dist;
        let corners = [
            nc - right * nw - up * nh,
            nc + right * nw - up * nh,
            nc + right * nw + up * nh,
            nc - right * nw + up * nh,
            fc - right * fw - up * fh,
            fc + right * fw - up * fh,
            fc + right * fw + up * fh,
            fc - right * fw + up * fh,
        ];
        let mut center = Vec3::ZERO;
        for pt in &corners {
            center += *pt;
        }
        center /= 8.0;
        let mut radius = 0.0_f32;
        for pt in &corners {
            radius = radius.max((*pt - center).length());
        }
        // Quantize radius to reduce cascade shimmer during camera rotation.
        radius = ((radius * 16.0).ceil() / 16.0).max(2.0);
        let extent = radius * 2.0;
        let texel_size = extent / res;

        let center_ls = light_rot.transform_point3(center);
        let snapped_ls = Vec3::new(
            (center_ls.x / texel_size).round() * texel_size,
            (center_ls.y / texel_size).round() * texel_size,
            center_ls.z,
        );
        let snapped_world = light_rot_inv.transform_point3(snapped_ls);

        let back_dist = (radius * 3.0).max(40.0);
        let depth_span = back_dist + (radius * 2.0).max(24.0);
        let view = glam::camera::rh::view::look_at_mat4(
            snapped_world - dir * back_dist,
            snapped_world,
            up_l,
        );
        let proj = glam::camera::rh::proj::directx::orthographic(
            -radius, radius, -radius, radius, 0.0, depth_span,
        );
        matrices[c] = proj * view;
        prev_dist = curr_dist;
    }

    (
        matrices,
        [splits[0], splits[1], splits[2], max_dist],
        cascade_count,
    )
}

/// Computes a right-handed `[0, 1]` perspective view-projection matrix for a spot light.
pub fn compute_spot_view_proj(pos: Vec3, dir: Vec3, outer_angle_rad: f32, range: f32) -> Mat4 {
    let forward = dir.normalize_or(Vec3::NEG_Y);
    let up = if forward.dot(Vec3::Y).abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let fov = (outer_angle_rad * 2.0).clamp(0.15, std::f32::consts::PI - 0.15);
    let far = range.max(1.0);
    let near = 0.25_f32.min(far * 0.25);
    let view = glam::camera::rh::view::look_at_mat4(pos, pos + forward, up);
    let proj = glam::camera::rh::proj::directx::perspective(fov, 1.0, near, far);
    proj * view
}

/// Computes 6 right-handed `[0, 1]` 90° perspective view-projection matrices matching the
/// exact `+X, -X, +Y, -Y, +Z, -Z` face selection in `PBR_SHADER_WGSL`.
pub fn compute_point_face_view_projs(pos: Vec3, range: f32) -> [Mat4; 6] {
    let far = range.max(1.0);
    let near = 0.2_f32.min(far * 0.25);
    let proj = glam::camera::rh::proj::directx::perspective(FRAC_PI_2, 1.0, near, far);
    let faces: [(Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y),
        (Vec3::NEG_X, Vec3::Y),
        (Vec3::Y, Vec3::NEG_Z),
        (Vec3::NEG_Y, Vec3::Z),
        (Vec3::Z, Vec3::Y),
        (Vec3::NEG_Z, Vec3::Y),
    ];
    std::array::from_fn(|i| {
        let (dir, up) = faces[i];
        let view = glam::camera::rh::view::look_at_mat4(pos, pos + dir, up);
        proj * view
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::camera_from_basis;
    use crate::virtual_geo::{aabb_in_frustum, extract_frustum_planes};
    use zulvox_query::CameraBasisInfo;

    #[test]
    fn shadow_cascade_culling_excludes_distant_casters_from_near_cascade() {
        let cam = camera_from_basis(
            CameraBasisInfo {
                entity_id: None,
                projection: "perspective".to_string(),
                eye: [0.0, 2.0, 10.0],
                target: [0.0, 2.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 60.0,
                ortho_size: 12.0,
                near: 0.1,
                far: 200.0,
                pixels_per_unit: 16.0,
                pixel_snap: false,
            },
            1280,
            720,
        );
        let cfg = ShadowConfig {
            cascades: 3,
            max_distance: 120.0,
            ..ShadowConfig::default()
        };
        let (mats, _splits, count) = compute_csm_cascades(
            &cam,
            Vec3::new(-0.35, -0.85, -0.45).normalize(),
            &cfg,
            1024,
        );
        assert_eq!(count, 3);
        let planes_c0 = extract_frustum_planes(mats[0]);
        let planes_c2 = extract_frustum_planes(mats[2]);

        // Caster right in front of the camera (z = 2) should appear in cascade 0.
        assert!(aabb_in_frustum([-1.0, 0.0, 1.0], [1.0, 2.0, 3.0], &planes_c0));
        // Caster far off at z = -90 (within 120m far cascade, well outside cascade 0) should be culled from cascade 0.
        assert!(!aabb_in_frustum(
            [-1.0, 0.0, -91.0],
            [1.0, 2.0, -89.0],
            &planes_c0
        ));
        assert!(aabb_in_frustum(
            [-1.0, 0.0, -91.0],
            [1.0, 2.0, -89.0],
            &planes_c2
        ));
    }
}
