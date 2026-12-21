use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use zulvox_contract::PostFxConfig;

pub const HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const HDR_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PostFxUniforms {
    /// `threshold, knee, intensity, radius`
    pub bloom_params: [f32; 4],
    /// `exposure, vignette, contrast, saturation`
    pub grade_params: [f32; 4],
    /// `inv_src_w, inv_src_h, inv_bloom_w, inv_bloom_h`
    pub texel_params: [f32; 4],
    /// `chromatic_aberration, bloom_enabled, 0, 0`
    pub extra_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PostFxUniforms>() == 64);

const POSTFX_SHADER_WGSL: &str = r#"
struct PostFxUniforms {
    bloom_params: vec4<f32>,
    grade_params: vec4<f32>,
    texel_params: vec4<f32>,
    extra_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_src: texture_2d<f32>;
@group(1) @binding(1)
var s_linear: sampler;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) idx: u32) -> FullscreenOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let pos = positions[idx];
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return out;
}

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let finite_x = (c.x == c.x) && (c.x <= 1e6) && (c.x >= -1e6);
    let finite_y = (c.y == c.y) && (c.y <= 1e6) && (c.y >= -1e6);
    let finite_z = (c.z == c.z) && (c.z <= 1e6) && (c.z >= -1e6);
    let sx = select(0.0, max(c.x, 0.0), finite_x);
    let sy = select(0.0, max(c.y, 0.0), finite_y);
    let sz = select(0.0, max(c.z, 0.0), finite_z);
    return min(vec3<f32>(sx, sy, sz), vec3<f32>(16.0));
}

fn extract_bloom(col: vec3<f32>) -> vec3<f32> {
    let br = max(col.r, max(col.g, col.b));
    let threshold = max(pfx.bloom_params.x, 0.0);
    let knee = max(pfx.bloom_params.y, 0.0001);
    var soft = br - threshold + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 0.00001);
    let contrib = max(soft, br - threshold) / max(br, 0.00001);
    return col * max(contrib, 0.0);
}

@fragment
fn fs_prefilter(in: FullscreenOut) -> @location(0) vec4<f32> {
    let d = pfx.texel_params.xy * 0.5;
    let c0 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>(-d.x, -d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c1 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>( d.x, -d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c2 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>(-d.x,  d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c3 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>( d.x,  d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let avg = (c0 + c1 + c2 + c3) * 0.25;
    return vec4<f32>(extract_bloom(avg), 1.0);
}

@fragment
fn fs_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let d = pfx.texel_params.zw * 0.5;
    let center = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c0 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>(-d.x, -d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c1 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>( d.x, -d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c2 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>(-d.x,  d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c3 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>( d.x,  d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    return vec4<f32>(center * 0.5 + (c0 + c1 + c2 + c3) * 0.125, 1.0);
}

fn gaussian_blur(uv: vec2<f32>, step: vec2<f32>) -> vec3<f32> {
    var acc = sanitize_hdr(textureSample(t_src, s_linear, uv).rgb) * 0.227027;
    let w1 = 0.1945946;
    let w2 = 0.1216216;
    let w3 = 0.054054;
    let w4 = 0.016216;
    acc = acc + sanitize_hdr(textureSample(t_src, s_linear, clamp(uv + step * 1.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb) * w1;
    acc = acc + sanitize_hdr(textureSample(t_src, s_linear, clamp(uv - step * 1.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb) * w1;
    acc = acc + sanitize_hdr(textureSample(t_src, s_linear, clamp(uv + step * 2.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb) * w2;
    acc = acc + sanitize_hdr(textureSample(t_src, s_linear, clamp(uv - step * 2.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb) * w2;
    acc = acc + sanitize_hdr(textureSample(t_src, s_linear, clamp(uv + step * 3.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb) * w3;
    acc = acc + sanitize_hdr(textureSample(t_src, s_linear, clamp(uv - step * 3.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb) * w3;
    acc = acc + sanitize_hdr(textureSample(t_src, s_linear, clamp(uv + step * 4.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb) * w4;
    acc = acc + sanitize_hdr(textureSample(t_src, s_linear, clamp(uv - step * 4.0, vec2<f32>(0.0), vec2<f32>(1.0))).rgb) * w4;
    return acc;
}

@fragment
fn fs_blur_h(in: FullscreenOut) -> @location(0) vec4<f32> {
    let radius = max(pfx.bloom_params.w, 0.25);
    let step = vec2<f32>(pfx.texel_params.z * radius, 0.0);
    return vec4<f32>(gaussian_blur(in.uv, step), 1.0);
}

@fragment
fn fs_blur_v(in: FullscreenOut) -> @location(0) vec4<f32> {
    let radius = max(pfx.bloom_params.w, 0.25);
    let step = vec2<f32>(0.0, pfx.texel_params.w * radius);
    return vec4<f32>(gaussian_blur(in.uv, step), 1.0);
}
"#;

const COMPOSITE_SHADER_WGSL: &str = r#"
struct PostFxUniforms {
    bloom_params: vec4<f32>,
    grade_params: vec4<f32>,
    texel_params: vec4<f32>,
    extra_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_hdr: texture_2d<f32>;
@group(1) @binding(1)
var t_bloom: texture_2d<f32>;
@group(1) @binding(2)
var s_linear: sampler;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) idx: u32) -> FullscreenOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let pos = positions[idx];
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return out;
}

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let finite_x = (c.x == c.x) && (c.x <= 1e6) && (c.x >= -1e6);
    let finite_y = (c.y == c.y) && (c.y <= 1e6) && (c.y >= -1e6);
    let finite_z = (c.z == c.z) && (c.z <= 1e6) && (c.z >= -1e6);
    let sx = select(0.0, max(c.x, 0.0), finite_x);
    let sy = select(0.0, max(c.y, 0.0), finite_y);
    let sz = select(0.0, max(c.z, 0.0), finite_z);
    return vec3<f32>(sx, sy, sz);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let centered = in.uv - vec2<f32>(0.5);
    let ca = max(pfx.extra_params.x, 0.0);
    let shift = centered * ca * 0.012;
    let r = textureSample(t_hdr, s_linear, clamp(in.uv + shift, vec2<f32>(0.0), vec2<f32>(1.0))).r;
    let g = textureSample(t_hdr, s_linear, in.uv).g;
    let b = textureSample(t_hdr, s_linear, clamp(in.uv - shift, vec2<f32>(0.0), vec2<f32>(1.0))).b;
    var hdr = sanitize_hdr(vec3<f32>(r, g, b));

    let bloom = min(sanitize_hdr(textureSample(t_bloom, s_linear, in.uv).rgb), vec3<f32>(16.0));
    let bloom_strength = max(pfx.bloom_params.z, 0.0) * pfx.extra_params.y;
    hdr = hdr + bloom * bloom_strength;

    hdr = hdr * max(pfx.grade_params.x, 0.0);
    var col = aces_tonemap(hdr);

    let contrast = max(pfx.grade_params.z, 0.0);
    col = max((col - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5), vec3<f32>(0.0));

    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = max(pfx.grade_params.w, 0.0);
    col = max(mix(vec3<f32>(luma), col, sat), vec3<f32>(0.0));

    let vignette = clamp(pfx.grade_params.y, 0.0, 1.0);
    let dist = length(centered * 2.0);
    let vig_mask = 1.0 - vignette * smoothstep(0.45, 1.45, dist);
    col = clamp(col * vig_mask, vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(col, 1.0);
}
"#;

pub struct PostFxTargets {
    width: u32,
    height: u32,
    bloom_w: u32,
    bloom_h: u32,
    _hdr_color: wgpu::Texture,
    pub hdr_color_view: wgpu::TextureView,
    _hdr_depth: wgpu::Texture,
    pub hdr_depth_view: wgpu::TextureView,
    _bloom_a: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    _bloom_b: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    _bloom_tmp: wgpu::Texture,
    bloom_tmp_view: wgpu::TextureView,
    prefilter_bg: wgpu::BindGroup,
    down_bg: wgpu::BindGroup,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    composite_bg: wgpu::BindGroup,
    bloom_initialized: bool,
}

impl PostFxTargets {
    fn new(
        device: &wgpu::Device,
        single_bgl: &wgpu::BindGroupLayout,
        comp_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
    ) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);
        let bloom_w = (width / 4).max(1);
        let bloom_h = (height / 4).max(1);

        let make_tex = |label: &str, w: u32, h: u32, format: wgpu::TextureFormat, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };

        let hdr_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let hdr_color = make_tex(
            "zulvox-hdr-color",
            width,
            height,
            HDR_COLOR_FORMAT,
            hdr_usage,
        );
        let hdr_depth = make_tex(
            "zulvox-hdr-depth",
            width,
            height,
            HDR_DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let bloom_a = make_tex(
            "zulvox-bloom-a",
            half_w,
            half_h,
            HDR_COLOR_FORMAT,
            hdr_usage,
        );
        let bloom_b = make_tex(
            "zulvox-bloom-b",
            bloom_w,
            bloom_h,
            HDR_COLOR_FORMAT,
            hdr_usage,
        );
        let bloom_tmp = make_tex(
            "zulvox-bloom-tmp",
            bloom_w,
            bloom_h,
            HDR_COLOR_FORMAT,
            hdr_usage,
        );

        let hdr_color_view = hdr_color.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_depth_view = hdr_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_a_view = bloom_a.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_b_view = bloom_b.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_tmp_view = bloom_tmp.create_view(&wgpu::TextureViewDescriptor::default());

        let make_single = |label: &str, view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: single_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        };

        let prefilter_bg = make_single("zulvox-pfx-prefilter-bg", &hdr_color_view);
        let down_bg = make_single("zulvox-pfx-down-bg", &bloom_a_view);
        let blur_h_bg = make_single("zulvox-pfx-blur-h-bg", &bloom_b_view);
        let blur_v_bg = make_single("zulvox-pfx-blur-v-bg", &bloom_tmp_view);
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pfx-composite-bg"),
            layout: comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bloom_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        Self {
            width,
            height,
            bloom_w,
            bloom_h,
            _hdr_color: hdr_color,
            hdr_color_view,
            _hdr_depth: hdr_depth,
            hdr_depth_view,
            _bloom_a: bloom_a,
            bloom_a_view,
            _bloom_b: bloom_b,
            bloom_b_view,
            _bloom_tmp: bloom_tmp,
            bloom_tmp_view,
            prefilter_bg,
            down_bg,
            blur_h_bg,
            blur_v_bg,
            composite_bg,
            bloom_initialized: false,
        }
    }
}

pub struct PostFxPass {
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    single_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,
    comp_layout: wgpu::PipelineLayout,
    comp_shader: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    prefilter_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    blur_h_pipeline: wgpu::RenderPipeline,
    blur_v_pipeline: wgpu::RenderPipeline,
    composite_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    targets: Option<PostFxTargets>,
}

impl PostFxPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let single_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-single-bgl"),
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
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-comp-bgl"),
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

        let init_u = PostFxUniforms::zeroed();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-pfx-ubo"),
            contents: bytemuck::bytes_of(&init_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pfx-uniform-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-pfx-linear-clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..wgpu::SamplerDescriptor::default()
        });

        let pfx_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-shader"),
            source: wgpu::ShaderSource::Wgsl(POSTFX_SHADER_WGSL.into()),
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-composite-shader"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_SHADER_WGSL.into()),
        });

        let single_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-pfx-single-layout"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&single_bgl)],
            immediate_size: 0,
        });
        let comp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-pfx-comp-layout"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&comp_bgl)],
            immediate_size: 0,
        });

        let make_single_pipe = |label: &str, entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&single_layout),
                vertex: wgpu::VertexState {
                    module: &pfx_shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &pfx_shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_COLOR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let prefilter_pipeline = make_single_pipe("zulvox-pfx-prefilter", "fs_prefilter");
        let downsample_pipeline = make_single_pipe("zulvox-pfx-downsample", "fs_downsample");
        let blur_h_pipeline = make_single_pipe("zulvox-pfx-blur-h", "fs_blur_h");
        let blur_v_pipeline = make_single_pipe("zulvox-pfx-blur-v", "fs_blur_v");

        Self {
            uniform_buf,
            uniform_bg,
            single_bgl,
            comp_bgl,
            comp_layout,
            comp_shader,
            sampler,
            prefilter_pipeline,
            downsample_pipeline,
            blur_h_pipeline,
            blur_v_pipeline,
            composite_pipelines: HashMap::new(),
            targets: None,
        }
    }

    pub fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        let matches = self
            .targets
            .as_ref()
            .is_some_and(|t| t.width == w && t.height == h);
        if !matches {
            self.targets = Some(PostFxTargets::new(
                device,
                &self.single_bgl,
                &self.comp_bgl,
                &self.sampler,
                w,
                h,
            ));
        }
    }

    pub fn targets(&self) -> &PostFxTargets {
        self.targets
            .as_ref()
            .expect("ensure_targets must be called before targets")
    }

    fn ensure_composite_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.composite_pipelines.contains_key(&format) {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-pfx-composite"),
            layout: Some(&self.comp_layout),
            vertex: wgpu::VertexState {
                module: &self.comp_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.comp_shader,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        self.composite_pipelines.insert(format, pipe);
    }

    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        config: &PostFxConfig,
    ) {
        self.ensure_composite_pipeline(device, target_format);
        let targets = self
            .targets
            .as_mut()
            .expect("ensure_targets must be called before encode");

        let bloom = config.bloom.clone().unwrap_or_default();
        let bloom_enabled = bloom.enabled && bloom.intensity > 0.0;
        let uniforms = PostFxUniforms {
            bloom_params: [
                bloom.threshold.max(0.0),
                bloom.knee.max(0.0001),
                bloom.intensity.max(0.0),
                bloom.radius.max(0.25),
            ],
            grade_params: [
                config.exposure.max(0.0),
                config.vignette.clamp(0.0, 1.0),
                config.contrast.max(0.0),
                config.saturation.max(0.0),
            ],
            texel_params: [
                1.0 / targets.width as f32,
                1.0 / targets.height as f32,
                1.0 / targets.bloom_w as f32,
                1.0 / targets.bloom_h as f32,
            ],
            extra_params: [
                config.chromatic_aberration.max(0.0),
                if bloom_enabled { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if bloom_enabled {
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-prefilter-pass",
                &targets.bloom_a_view,
                &self.prefilter_pipeline,
                &self.uniform_bg,
                &targets.prefilter_bg,
            );
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-downsample-pass",
                &targets.bloom_b_view,
                &self.downsample_pipeline,
                &self.uniform_bg,
                &targets.down_bg,
            );
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-blur-h-pass",
                &targets.bloom_tmp_view,
                &self.blur_h_pipeline,
                &self.uniform_bg,
                &targets.blur_h_bg,
            );
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-blur-v-pass",
                &targets.bloom_b_view,
                &self.blur_v_pipeline,
                &self.uniform_bg,
                &targets.blur_v_bg,
            );
            targets.bloom_initialized = true;
        } else if !targets.bloom_initialized {
            let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-pfx-bloom-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.bloom_b_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            targets.bloom_initialized = true;
        }

        let comp_pipe = &self.composite_pipelines[&target_format];
        run_fullscreen_pass(
            encoder,
            "zulvox-pfx-composite-pass",
            target_view,
            comp_pipe,
            &self.uniform_bg,
            &targets.composite_bg,
        );
    }
}

fn run_fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target_view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    uniform_bg: &wgpu::BindGroup,
    src_bg: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, uniform_bg, &[]);
    pass.set_bind_group(1, src_bg, &[]);
    pass.draw(0..3, 0..1);
}
