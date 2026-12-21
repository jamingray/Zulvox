use glam::{Mat4, Vec3};

pub const SHADOW_SHADER_WGSL: &str = r#"
struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_pad: vec4<f32>,
}

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_fwd: vec4<f32>,
    ambient: vec4<f32>,
    fog_color_density: vec4<f32>,
    light_count_pad: vec4<u32>,
    time_params: vec4<f32>,
    lights: array<GpuLight, 8>,
    light_view_proj: mat4x4<f32>,
    shadow_params: vec4<f32>,
    shadow_extra: vec4<f32>,
}

struct DrawUniform {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_flags: vec4<f32>,
    entity_id_pad: vec4<u32>,
    custom_params: array<vec4<f32>, 4>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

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
    return frame.light_view_proj * wp;
}
"#;

pub const SHADOW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const MIN_SHADOW_RESOLUTION: u32 = 128;
const MAX_SHADOW_RESOLUTION: u32 = 4096;

pub(crate) struct ShadowDraw<'a> {
    pub draw_idx: u32,
    pub vb: &'a wgpu::Buffer,
    pub ib: &'a wgpu::Buffer,
    pub index_count: u32,
}

pub struct ShadowResources {
    pub resolution: u32,
    shadow_tex: wgpu::Texture,
    pub shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    pub shadow_bgl: wgpu::BindGroupLayout,
    pub shadow_bg: wgpu::BindGroup,
    shadow_pipeline: wgpu::RenderPipeline,
    initialized: bool,
}

impl ShadowResources {
    pub fn new(
        device: &wgpu::Device,
        frame_bgl: &wgpu::BindGroupLayout,
        draws_bgl: &wgpu::BindGroupLayout,
        vertex_layout: wgpu::VertexBufferLayout<'static>,
        initial_resolution: u32,
    ) -> Self {
        let resolution = initial_resolution.clamp(MIN_SHADOW_RESOLUTION, MAX_SHADOW_RESOLUTION);
        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-shadow-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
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
        let (shadow_tex, shadow_view, shadow_bg) =
            create_shadow_target(device, &shadow_bgl, &shadow_sampler, resolution);

        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-shadow-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_SHADER_WGSL.into()),
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-shadow-layout"),
            bind_group_layouts: &[Some(frame_bgl), Some(draws_bgl)],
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
            shadow_tex,
            shadow_view,
            shadow_sampler,
            shadow_bgl,
            shadow_bg,
            shadow_pipeline,
            initialized: false,
        }
    }

    pub fn ensure_resolution(&mut self, device: &wgpu::Device, resolution: u32) {
        let target_res = resolution.clamp(MIN_SHADOW_RESOLUTION, MAX_SHADOW_RESOLUTION);
        if self.resolution == target_res {
            return;
        }
        let (shadow_tex, shadow_view, shadow_bg) =
            create_shadow_target(device, &self.shadow_bgl, &self.shadow_sampler, target_res);
        self.shadow_tex = shadow_tex;
        self.shadow_view = shadow_view;
        self.shadow_bg = shadow_bg;
        self.resolution = target_res;
        self.initialized = false;
    }

    /// Ensures the depth attachment is cleared at least once on DX12 before being sampled
    /// unconditionally in uniform fragment control flow when shadows are disabled.
    pub fn ensure_initialized(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.initialized {
            return;
        }
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-shadow-init-clear"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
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
        self.initialized = true;
    }

    pub(crate) fn encode_shadow_pass<'a>(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame_bg: &wgpu::BindGroup,
        draws_bg: &wgpu::BindGroup,
        casters: impl IntoIterator<Item = ShadowDraw<'a>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-shadow-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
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
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, frame_bg, &[]);
        pass.set_bind_group(1, draws_bg, &[]);
        for caster in casters {
            pass.set_vertex_buffer(0, caster.vb.slice(..));
            pass.set_index_buffer(caster.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(
                0..caster.index_count,
                0,
                caster.draw_idx..(caster.draw_idx + 1),
            );
        }
        drop(pass);
        self.initialized = true;
    }
}

fn create_shadow_target(
    device: &wgpu::Device,
    shadow_bgl: &wgpu::BindGroupLayout,
    shadow_sampler: &wgpu::Sampler,
    resolution: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
    let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("zulvox-shadow-map"),
        size: wgpu::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SHADOW_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("zulvox-shadow-bg"),
        layout: shadow_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
        ],
    });
    (shadow_tex, shadow_view, shadow_bg)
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

    // Pure light-orientation frame centered at world origin so snapping focus_center keeps
    // every static world vertex locked to a constant sub-texel shadow phase.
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
