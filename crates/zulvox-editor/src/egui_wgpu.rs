//! Custom `wgpu 31` renderer backend for `egui 0.38.1`.
//!
//! Avoids `egui-wgpu` (which pins `wgpu 30`) and handles premultiplied sRGBA
//! vertex colors + `ImageData::Color` atlases accurately on both `Rgba8UnormSrgb`
//! offscreen PNG targets and `Bgra8UnormSrgb`/`Rgba8UnormSrgb` swapchains.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use egui::epaint::{ClippedPrimitive, ImageData, ImageDelta, Primitive, Vertex};
use egui::{TextureFilter, TextureId, TextureOptions, TextureWrapMode, TexturesDelta};

const EGUI_WGSL: &str = r#"
struct ScreenUniforms {
    screen_size_points: vec2<f32>,
    _pad: vec2<f32>,
}

struct TexUniforms {
    // x = 1.0 when texture is already linear premultiplied RGBA (e.g. Rgba8UnormSrgb viewport),
    //     0.0 when texture is premultiplied sRGBA stored in Rgba8Unorm (egui ColorImage/font atlas).
    flags: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> screen_u: ScreenUniforms;

@group(1) @binding(0)
var t_color: texture_2d<f32>;
@group(1) @binding(1)
var s_color: sampler;
@group(1) @binding(2)
var<uniform> tex_u: TexUniforms;

struct VertexIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}

fn srgb_channel_to_linear(c: f32) -> f32 {
    let clamped = clamp(c, 0.0, 1.0);
    if (clamped <= 0.04045) {
        return clamped / 12.92;
    }
    return pow((clamped + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_channel_to_linear(rgb.r),
        srgb_channel_to_linear(rgb.g),
        srgb_channel_to_linear(rgb.b),
    );
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let sz = max(screen_u.screen_size_points, vec2<f32>(1.0, 1.0));
    let ndc_x = (in.pos.x / sz.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / sz.y) * 2.0;
    var out: VertexOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_color, s_color, in.uv);
    let vert_a = clamp(in.color.a, 0.0, 1.0);
    let vert_srgb = select(vec3<f32>(0.0), in.color.rgb / max(vert_a, 0.0001), vert_a > 0.0001);

    if (tex_u.flags.x > 0.5) {
        // External linear premultiplied texture (offscreen Rgba8UnormSrgb 3D/2D viewport).
        let tint_lin = srgb_to_linear(vert_srgb);
        return vec4<f32>(tex.rgb * tint_lin * vert_a, tex.a * vert_a);
    }

    // egui ColorImage / font atlas: premultiplied sRGBA uploaded as Rgba8Unorm.
    let tex_a = clamp(tex.a, 0.0, 1.0);
    let tex_srgb = select(vec3<f32>(0.0), tex.rgb / max(tex_a, 0.0001), tex_a > 0.0001);
    let out_a = tex_a * vert_a;
    let out_rgb_lin = srgb_to_linear(tex_srgb * vert_srgb) * out_a;
    return vec4<f32>(out_rgb_lin, out_a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScreenUniforms {
    screen_size_points: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TexUniforms {
    flags: [f32; 4],
}

struct ManagedTexture {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    size: [u32; 2],
}

struct ExternalTexture {
    bind_group: wgpu::BindGroup,
}

struct DrawBatch {
    clip_rect: [u32; 4],
    texture_id: TextureId,
    index_start: u32,
    index_count: u32,
    vertex_offset: i32,
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 8,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Unorm8x4,
        offset: 16,
        shader_location: 2,
    },
];

pub struct EguiWgpuPainter {
    output_format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    tex_bgl: wgpu::BindGroupLayout,
    screen_buf: wgpu::Buffer,
    screen_bg: wgpu::BindGroup,
    tex_srgb_buf: wgpu::Buffer,
    tex_linear_buf: wgpu::Buffer,
    samplers: HashMap<(u8, u8), wgpu::Sampler>,
    managed_textures: HashMap<TextureId, ManagedTexture>,
    external_textures: HashMap<TextureId, ExternalTexture>,
    vertex_buf: wgpu::Buffer,
    vertex_capacity_bytes: u64,
    index_buf: wgpu::Buffer,
    index_capacity_bytes: u64,
    scratch_vertices: Vec<Vertex>,
    scratch_indices: Vec<u32>,
    scratch_batches: Vec<DrawBatch>,
}

fn sampler_key(options: TextureOptions) -> (u8, u8) {
    let f = match options.magnification {
        TextureFilter::Nearest => 0,
        TextureFilter::Linear => 1,
    };
    let w = match options.wrap_mode {
        TextureWrapMode::ClampToEdge => 0,
        TextureWrapMode::Repeat => 1,
        TextureWrapMode::MirroredRepeat => 2,
    };
    (f, w)
}

fn create_sampler(device: &wgpu::Device, key: (u8, u8)) -> wgpu::Sampler {
    let filter = if key.0 == 0 {
        wgpu::FilterMode::Nearest
    } else {
        wgpu::FilterMode::Linear
    };
    let address = match key.1 {
        1 => wgpu::AddressMode::Repeat,
        2 => wgpu::AddressMode::MirrorRepeat,
        _ => wgpu::AddressMode::ClampToEdge,
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("zulvox-egui-sampler"),
        address_mode_u: address,
        address_mode_v: address,
        address_mode_w: address,
        mag_filter: filter,
        min_filter: filter,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    })
}

fn color_image_bytes(image: &ImageData) -> ([u32; 2], Vec<u8>) {
    match image {
        ImageData::Color(img) => {
            let [w, h] = img.resolution();
            let mut bytes = Vec::with_capacity(w * h * 4);
            for px in img.pixels() {
                bytes.extend_from_slice(&px.to_array());
            }
            ([w as u32, h as u32], bytes)
        }
    }
}

impl EguiWgpuPainter {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-egui-wgsl"),
            source: wgpu::ShaderSource::Wgsl(EGUI_WGSL.into()),
        });

        let screen_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-egui-screen-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-egui-tex-bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-egui-pipeline-layout"),
            bind_group_layouts: &[Some(&screen_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-egui-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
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
            }),
            multiview_mask: None,
            cache: None,
        });

        let screen_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-egui-screen-ubo"),
            size: std::mem::size_of::<ScreenUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let screen_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-egui-screen-bg"),
            layout: &screen_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: screen_buf.as_entire_binding(),
            }],
        });

        let tex_srgb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-egui-tex-srgb-ubo"),
            size: std::mem::size_of::<TexUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &tex_srgb_buf,
            0,
            bytemuck::bytes_of(&TexUniforms { flags: [0.0; 4] }),
        );

        let tex_linear_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-egui-tex-linear-ubo"),
            size: std::mem::size_of::<TexUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &tex_linear_buf,
            0,
            bytemuck::bytes_of(&TexUniforms {
                flags: [1.0, 0.0, 0.0, 0.0],
            }),
        );

        let init_v_bytes = 64 * 1024u64;
        let init_i_bytes = 32 * 1024u64;
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-egui-vb"),
            size: init_v_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-egui-ib"),
            size: init_i_bytes,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            output_format: format,
            pipeline,
            tex_bgl,
            screen_buf,
            screen_bg,
            tex_srgb_buf,
            tex_linear_buf,
            samplers: HashMap::new(),
            managed_textures: HashMap::new(),
            external_textures: HashMap::new(),
            vertex_buf,
            vertex_capacity_bytes: init_v_bytes,
            index_buf,
            index_capacity_bytes: init_i_bytes,
            scratch_vertices: Vec::new(),
            scratch_indices: Vec::new(),
            scratch_batches: Vec::new(),
        }
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.output_format
    }

    /// Registers or replaces an external linear-sampled texture view (such as the
    /// offscreen `Rgba8UnormSrgb` viewport texture bound as `TextureId::User(1)`).
    pub fn register_external_texture(
        &mut self,
        device: &wgpu::Device,
        id: TextureId,
        view: &wgpu::TextureView,
    ) {
        let key = (1u8, 0u8); // Linear, ClampToEdge
        let sampler = self
            .samplers
            .entry(key)
            .or_insert_with(|| create_sampler(device, key));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-egui-external-tex-bg"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.tex_linear_buf.as_entire_binding(),
                },
            ],
        });
        self.external_textures
            .insert(id, ExternalTexture { bind_group });
    }

    pub fn unregister_external_texture(&mut self, id: TextureId) {
        self.external_textures.remove(&id);
    }

    /// Applies and drains `TexturesDelta` so `TexturesDelta::drop` never panics.
    pub fn apply_textures_delta(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        delta: &mut TexturesDelta,
    ) {
        let sets: Vec<_> = delta.set.drain().collect();
        for (id, deltas) in sets {
            for image_delta in deltas {
                self.update_texture(device, queue, id, &image_delta);
            }
        }
        for id in delta.free.drain() {
            self.managed_textures.remove(&id);
        }
    }

    fn update_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: TextureId,
        delta: &ImageDelta,
    ) {
        let ([w, h], bytes) = color_image_bytes(&delta.image);
        if w == 0 || h == 0 {
            return;
        }

        if let Some([ox, oy]) = delta.pos
            && let Some(existing) = self.managed_textures.get(&id)
            && ox as u32 + w <= existing.size[0]
            && oy as u32 + h <= existing.size[1]
        {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &existing.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: ox as u32,
                        y: oy as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            return;
        }

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-egui-managed-tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let skey = sampler_key(delta.options);
        let sampler = self
            .samplers
            .entry(skey)
            .or_insert_with(|| create_sampler(device, skey));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-egui-managed-tex-bg"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.tex_srgb_buf.as_entire_binding(),
                },
            ],
        });
        self.managed_textures.insert(
            id,
            ManagedTexture {
                texture,
                bind_group,
                size: [w, h],
            },
        );
    }

    fn ensure_buffers(&mut self, device: &wgpu::Device, v_bytes: u64, i_bytes: u64) {
        if v_bytes > self.vertex_capacity_bytes {
            let new_cap = v_bytes.next_power_of_two().max(64 * 1024);
            self.vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-egui-vb"),
                size: new_cap,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vertex_capacity_bytes = new_cap;
        }
        if i_bytes > self.index_capacity_bytes {
            let new_cap = i_bytes.next_power_of_two().max(32 * 1024);
            self.index_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-egui-ib"),
                size: new_cap,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.index_capacity_bytes = new_cap;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        width_px: u32,
        height_px: u32,
        pixels_per_point: f32,
        primitives: &[ClippedPrimitive],
        clear_color: wgpu::Color,
    ) {
        let ppp = pixels_per_point.max(0.1);
        let screen_pts = [(width_px as f32) / ppp, (height_px as f32) / ppp];
        queue.write_buffer(
            &self.screen_buf,
            0,
            bytemuck::bytes_of(&ScreenUniforms {
                screen_size_points: screen_pts,
                _pad: [0.0; 2],
            }),
        );

        self.scratch_vertices.clear();
        self.scratch_indices.clear();
        self.scratch_batches.clear();

        for clipped in primitives {
            let Primitive::Mesh(mesh) = &clipped.primitive else {
                continue;
            };
            if mesh.indices.is_empty() || mesh.vertices.is_empty() {
                continue;
            }
            if !self.managed_textures.contains_key(&mesh.texture_id)
                && !self.external_textures.contains_key(&mesh.texture_id)
            {
                continue;
            }

            let min_x = (clipped.clip_rect.min.x * ppp).floor().max(0.0) as u32;
            let min_y = (clipped.clip_rect.min.y * ppp).floor().max(0.0) as u32;
            let max_x = (clipped.clip_rect.max.x * ppp).ceil().max(0.0) as u32;
            let max_y = (clipped.clip_rect.max.y * ppp).ceil().max(0.0) as u32;
            let min_x = min_x.min(width_px);
            let min_y = min_y.min(height_px);
            let max_x = max_x.min(width_px);
            let max_y = max_y.min(height_px);
            if max_x <= min_x || max_y <= min_y {
                continue;
            }

            let vertex_offset = self.scratch_vertices.len() as i32;
            let index_start = self.scratch_indices.len() as u32;
            self.scratch_vertices.extend_from_slice(&mesh.vertices);
            self.scratch_indices.extend_from_slice(&mesh.indices);
            let index_count = mesh.indices.len() as u32;

            self.scratch_batches.push(DrawBatch {
                clip_rect: [min_x, min_y, max_x - min_x, max_y - min_y],
                texture_id: mesh.texture_id,
                index_start,
                index_count,
                vertex_offset,
            });
        }

        let v_len = (self.scratch_vertices.len() * std::mem::size_of::<Vertex>()) as u64;
        let i_len = (self.scratch_indices.len() * std::mem::size_of::<u32>()) as u64;
        self.ensure_buffers(device, v_len, i_len);
        let v_bytes = bytemuck::cast_slice::<Vertex, u8>(&self.scratch_vertices);
        let i_bytes = bytemuck::cast_slice::<u32, u8>(&self.scratch_indices);
        if !v_bytes.is_empty() {
            queue.write_buffer(&self.vertex_buf, 0, v_bytes);
        }
        if !i_bytes.is_empty() {
            queue.write_buffer(&self.index_buf, 0, i_bytes);
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-egui-render-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        if self.scratch_batches.is_empty() {
            return;
        }

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.screen_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..v_bytes.len() as u64));
        pass.set_index_buffer(
            self.index_buf.slice(..i_bytes.len() as u64),
            wgpu::IndexFormat::Uint32,
        );

        for batch in &self.scratch_batches {
            let bg = self
                .managed_textures
                .get(&batch.texture_id)
                .map(|m| &m.bind_group)
                .or_else(|| {
                    self.external_textures
                        .get(&batch.texture_id)
                        .map(|e| &e.bind_group)
                });
            let Some(bg) = bg else {
                continue;
            };
            pass.set_bind_group(1, bg, &[]);
            pass.set_scissor_rect(
                batch.clip_rect[0],
                batch.clip_rect[1],
                batch.clip_rect[2],
                batch.clip_rect[3],
            );
            pass.draw_indexed(
                batch.index_start..(batch.index_start + batch.index_count),
                batch.vertex_offset,
                0..1,
            );
        }
    }
}
