//! Built-in Temporal Super Resolution (TSR) with YCoCg variance clamping and RCAS sharpening.
//!
//! Runs after `PostFxPass` (which outputs linear ACES-tonemapped color into `Rgba16Float`) and
//! presents sharpened output directly into the native-resolution target view.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;

use crate::postfx::{HDR_COLOR_FORMAT, HDR_DEPTH_FORMAT};

const TSR_STEADY_ALPHA: f32 = 0.12;
const TSR_VARIANCE_GAMMA: f32 = 1.25;
const RCAS_SHARPNESS: f32 = 0.35;

/// Computes the 16-phase Halton (2, 3) subpixel camera jitter in NDC units (`[-1/w, 1/w]`).
pub fn halton_jitter_ndc(frame_idx: u64, render_w: u32, render_h: u32) -> [f32; 2] {
    let idx = (frame_idx % 16) + 1;
    let h2 = halton(idx, 2) - 0.5;
    let h3 = halton(idx, 3) - 0.5;
    let w = render_w.max(1) as f32;
    let h = render_h.max(1) as f32;
    [h2 * 2.0 / w, h3 * 2.0 / h]
}

fn halton(mut index: u64, base: u64) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    let b = base as f32;
    while index > 0 {
        f /= b;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TsrUniforms {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    dims: [f32; 4],       // render_w, render_h, out_w, out_h
    params: [f32; 4],     // alpha, sharpness, variance_gamma, history_valid
    jitter_ndc: [f32; 4], // jx, jy, 0, 0
}

const _: () = assert!(std::mem::size_of::<TsrUniforms>() == 176);

const TSR_SHADER_WGSL: &str = r#"
struct TsrUniforms {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    dims: vec4<f32>,
    params: vec4<f32>,
    jitter_ndc: vec4<f32>,
}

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

@group(0) @binding(0)
var<uniform> u: TsrUniforms;

@group(1) @binding(0)
var t_curr: texture_2d<f32>;
@group(1) @binding(1)
var t_history: texture_2d<f32>;
@group(1) @binding(2)
var t_depth: texture_depth_2d;
@group(1) @binding(3)
var s_linear: sampler;

fn sanitize(c: vec3<f32>) -> vec3<f32> {
    let ok = (c.x == c.x) && (c.y == c.y) && (c.z == c.z);
    return clamp(select(vec3<f32>(0.0), c, ok), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(y: vec3<f32>) -> vec3<f32> {
    return clamp(
        vec3<f32>(
            y.x + y.y - y.z,
            y.x + y.z,
            y.x - y.y - y.z,
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32, inv_vp: mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = inv_vp * ndc;
    let inv_w = select(1.0, 1.0 / wp.w, abs(wp.w) > 1e-6);
    return wp.xyz * inv_w;
}

fn sample_history_catmull_rom(uv: vec2<f32>, out_dim: vec2<f32>) -> vec3<f32> {
    let sample_pos = uv * out_dim;
    let tex_pos1 = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - tex_pos1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1e-5));

    let inv_dim = 1.0 / out_dim;
    let tex_pos0 = (tex_pos1 - vec2<f32>(1.0)) * inv_dim;
    let tex_pos3 = (tex_pos1 + vec2<f32>(2.0)) * inv_dim;
    let tex_pos12 = (tex_pos1 + offset12) * inv_dim;

    let uv0 = clamp(vec2<f32>(tex_pos12.x, tex_pos0.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv1 = clamp(vec2<f32>(tex_pos0.x, tex_pos12.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv2 = clamp(vec2<f32>(tex_pos12.x, tex_pos12.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv3 = clamp(vec2<f32>(tex_pos3.x, tex_pos12.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv4 = clamp(vec2<f32>(tex_pos12.x, tex_pos3.y), vec2<f32>(0.0), vec2<f32>(1.0));

    let s0 = sanitize(textureSampleLevel(t_history, s_linear, uv0, 0.0).rgb);
    let s1 = sanitize(textureSampleLevel(t_history, s_linear, uv1, 0.0).rgb);
    let s2 = sanitize(textureSampleLevel(t_history, s_linear, uv2, 0.0).rgb);
    let s3 = sanitize(textureSampleLevel(t_history, s_linear, uv3, 0.0).rgb);
    let s4 = sanitize(textureSampleLevel(t_history, s_linear, uv4, 0.0).rgb);

    let wt0 = w12.x * w0.y;
    let wt1 = w0.x * w12.y;
    let wt2 = w12.x * w12.y;
    let wt3 = w3.x * w12.y;
    let wt4 = w12.x * w3.y;
    let wsum = wt0 + wt1 + wt2 + wt3 + wt4;
    let result = (s0 * wt0 + s1 * wt1 + s2 * wt2 + s3 * wt3 + s4 * wt4) / max(wsum, 1e-5);
    return sanitize(result);
}

@fragment
fn fs_tsr_resolve(in: FullscreenOut) -> @location(0) vec4<f32> {
    let render_dim = max(u.dims.xy, vec2<f32>(1.0));
    let out_dim = max(u.dims.zw, vec2<f32>(1.0));
    let render_texel = 1.0 / render_dim;
    let jitter_uv = vec2<f32>(u.jitter_ndc.x * 0.5, -u.jitter_ndc.y * 0.5);
    let curr_uv = clamp(in.uv + jitter_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let curr = sanitize(textureSampleLevel(t_curr, s_linear, curr_uv, 0.0).rgb);

    // 3x3 YCoCg variance AABB around the jitter-aligned current sample.
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let suv = clamp(curr_uv + vec2<f32>(f32(ox), f32(oy)) * render_texel, vec2<f32>(0.0), vec2<f32>(1.0));
            let s = rgb_to_ycocg(sanitize(textureSampleLevel(t_curr, s_linear, suv, 0.0).rgb));
            m1 = m1 + s;
            m2 = m2 + s * s;
        }
    }
    let mean = m1 / 9.0;
    let var_v = max(m2 / 9.0 - mean * mean, vec3<f32>(0.0));
    let sigma = sqrt(var_v);
    let gamma = max(u.params.z, 0.5);
    let box_min = mean - sigma * gamma;
    let box_max = mean + sigma * gamma;

    if (u.params.w < 0.5) {
        return vec4<f32>(curr, 1.0);
    }

    // 3x3 closest-depth dilation at jitter-aligned current UV for silhouette motion vectors.
    let dim_i = vec2<i32>(render_dim);
    let base_coord = clamp(vec2<i32>(curr_uv * render_dim), vec2<i32>(0), dim_i - vec2<i32>(1));
    var min_depth = 1.0;
    var best_coord = base_coord;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let c = clamp(base_coord + vec2<i32>(dx, dy), vec2<i32>(0), dim_i - vec2<i32>(1));
            let d = textureLoad(t_depth, c, 0);
            if (d < min_depth) {
                min_depth = d;
                best_coord = c;
            }
        }
    }
    let best_jit_uv = (vec2<f32>(best_coord) + vec2<f32>(0.5)) / render_dim;
    let best_unjit_uv = best_jit_uv - jitter_uv;
    let wp = reconstruct_world_pos(best_unjit_uv, min(min_depth, 0.9999), u.inv_view_proj);
    let prev_clip = u.prev_view_proj * vec4<f32>(wp, 1.0);
    if (prev_clip.w <= 1e-4) {
        return vec4<f32>(curr, 1.0);
    }
    let prev_ndc = prev_clip.xyz / prev_clip.w;
    let prev_best_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    let prev_uv = in.uv + (prev_best_uv - best_unjit_uv);
    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        return vec4<f32>(curr, 1.0);
    }

    let hist_raw = sample_history_catmull_rom(prev_uv, out_dim);
    let hist_clamped = ycocg_to_rgb(clamp(rgb_to_ycocg(hist_raw), box_min, box_max));
    let alpha = clamp(u.params.x, 0.0, 1.0);
    let out_rgb = sanitize(mix(hist_clamped, curr, alpha));
    return vec4<f32>(out_rgb, 1.0);
}
"#;

const RCAS_SHADER_WGSL: &str = r#"
struct TsrUniforms {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    dims: vec4<f32>,
    params: vec4<f32>,
    jitter_ndc: vec4<f32>,
}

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

@group(0) @binding(0)
var<uniform> u: TsrUniforms;

@group(1) @binding(0)
var t_resolved: texture_2d<f32>;
@group(1) @binding(1)
var s_linear: sampler;

fn sample_clamped(uv: vec2<f32>) -> vec3<f32> {
    let c = textureSampleLevel(t_resolved, s_linear, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let ok = (c.x == c.x) && (c.y == c.y) && (c.z == c.z);
    return clamp(select(vec3<f32>(0.0), c, ok), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_rcas_present(in: FullscreenOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / max(u.dims.zw, vec2<f32>(1.0));
    let c = sample_clamped(in.uv);
    // Disable RCAS sharpening when temporal history is invalid (frame 1 / reset) to avoid
    // amplifying single-frame bilinear upscaling stairsteps.
    if (u.params.w < 0.5) {
        return vec4<f32>(c, 1.0);
    }
    let n = sample_clamped(in.uv + vec2<f32>(0.0, -texel.y));
    let s = sample_clamped(in.uv + vec2<f32>(0.0, texel.y));
    let w = sample_clamped(in.uv + vec2<f32>(-texel.x, 0.0));
    let e = sample_clamped(in.uv + vec2<f32>(texel.x, 0.0));

    let mn4 = min(min(n, s), min(w, e));
    let mx4 = max(max(n, s), max(w, e));
    let hit_min = mn4 / max(4.0 * mx4, vec3<f32>(1e-4));
    let hit_max = (vec3<f32>(1.0) - mx4) / min(4.0 * mn4 - vec3<f32>(4.0), vec3<f32>(-1e-4));
    let lobe_rgb = max(-hit_min, hit_max);
    let max_lobe = max(max(lobe_rgb.r, lobe_rgb.g), lobe_rgb.b);
    let sharp = clamp(u.params.y, 0.0, 1.0);
    let w_peak = -sharp * 0.1875;
    let w_rcas = clamp(max(w_peak, max_lobe), -0.1875, 0.0);
    let out_rgb = clamp((c + (n + s + w + e) * w_rcas) / (1.0 + 4.0 * w_rcas), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(out_rgb, 1.0);
}
"#;

const MVEC_SHADER_WGSL: &str = r#"
struct TsrUniforms {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    dims: vec4<f32>,
    params: vec4<f32>,
    jitter_ndc: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u: TsrUniforms;

@group(1) @binding(0)
var t_depth: texture_depth_2d;
@group(1) @binding(1)
var out_mvec: texture_storage_2d<rgba16float, write>;

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32, inv_vp: mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = inv_vp * ndc;
    let inv_w = select(1.0, 1.0 / wp.w, abs(wp.w) > 1e-6);
    return wp.xyz * inv_w;
}

@compute @workgroup_size(8, 8, 1)
fn cs_dlss_mvec(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rw = u32(max(u.dims.x, 1.0));
    let rh = u32(max(u.dims.y, 1.0));
    if (gid.x >= rw || gid.y >= rh) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let fdim = vec2<f32>(f32(rw), f32(rh));
    let uv = (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / fdim;
    let depth = textureLoad(t_depth, coord, 0);
    if (u.params.w < 0.5 || depth >= 0.99999) {
        textureStore(out_mvec, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }
    let wp = reconstruct_world_pos(uv, depth, u.inv_view_proj);
    let prev_clip = u.prev_view_proj * vec4<f32>(wp, 1.0);
    if (prev_clip.w <= 1e-4) {
        textureStore(out_mvec, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    // Streamline DLSS expects (prev_uv - curr_uv) with mvecScale = {1, 1}.
    let mv = clamp(prev_uv - uv, vec2<f32>(-2.0), vec2<f32>(2.0));
    textureStore(out_mvec, coord, vec4<f32>(mv, 0.0, 0.0));
}
"#;

struct UpscalerTargets {
    render_w: u32,
    render_h: u32,
    out_w: u32,
    out_h: u32,
    depth_generation: u64,
    _input_tex: wgpu::Texture,
    input_view: wgpu::TextureView,
    _history_a: wgpu::Texture,
    history_a_view: wgpu::TextureView,
    _history_b: wgpu::Texture,
    history_b_view: wgpu::TextureView,
    dlss_mvec_tex: wgpu::Texture,
    dlss_out_tex: wgpu::Texture,
    dlss_out_view: wgpu::TextureView,
    dlss_out_was_sampled: bool,
    mvec_io_bg: wgpu::BindGroup,
    dlss_rcas_bg: wgpu::BindGroup,
    resolve_a_to_b_bg: wgpu::BindGroup,
    resolve_b_to_a_bg: wgpu::BindGroup,
    rcas_a_bg: wgpu::BindGroup,
    rcas_b_bg: wgpu::BindGroup,
}

/// Manages TSR temporal accumulation buffers, YCoCg reprojection resolve, DLSS motion vectors
/// + output UAV target, and RCAS presentation.
pub struct TemporalUpscaler {
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    mvec_uniform_bg: wgpu::BindGroup,
    resolve_bgl: wgpu::BindGroupLayout,
    rcas_bgl: wgpu::BindGroupLayout,
    mvec_io_bgl: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::RenderPipeline,
    mvec_pipeline: wgpu::ComputePipeline,
    rcas_shader: wgpu::ShaderModule,
    rcas_layout: wgpu::PipelineLayout,
    rcas_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    sampler: wgpu::Sampler,
    targets: Option<UpscalerTargets>,
    ping: bool,
    history_valid: bool,
    prev_view_proj: Option<Mat4>,
}

impl TemporalUpscaler {
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-tsr-ubo-bgl"),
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
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-tsr-resolve-bgl"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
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
        let rcas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-rcas-bgl"),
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
        let mvec_ubo_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-dlss-mvec-ubo-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let mvec_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-dlss-mvec-io-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let init = TsrUniforms::zeroed();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-tsr-ubo"),
            contents: bytemuck::bytes_of(&init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-tsr-ubo-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let mvec_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-dlss-mvec-ubo-bg"),
            layout: &mvec_ubo_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let tsr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-tsr-shader"),
            source: wgpu::ShaderSource::Wgsl(TSR_SHADER_WGSL.into()),
        });
        let rcas_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-rcas-shader"),
            source: wgpu::ShaderSource::Wgsl(RCAS_SHADER_WGSL.into()),
        });
        let mvec_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-dlss-mvec-shader"),
            source: wgpu::ShaderSource::Wgsl(MVEC_SHADER_WGSL.into()),
        });

        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-tsr-resolve-layout"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&resolve_bgl)],
            immediate_size: 0,
        });
        let rcas_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-rcas-layout"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&rcas_bgl)],
            immediate_size: 0,
        });
        let mvec_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-dlss-mvec-layout"),
            bind_group_layouts: &[Some(&mvec_ubo_bgl), Some(&mvec_io_bgl)],
            immediate_size: 0,
        });
        let mvec_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-dlss-mvec-pipe"),
            layout: Some(&mvec_layout),
            module: &mvec_shader,
            entry_point: Some("cs_dlss_mvec"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let resolve_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-tsr-resolve-pipe"),
            layout: Some(&resolve_layout),
            vertex: wgpu::VertexState {
                module: &tsr_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &tsr_shader,
                entry_point: Some("fs_tsr_resolve"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_COLOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-tsr-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..wgpu::SamplerDescriptor::default()
        });

        let _ = HDR_DEPTH_FORMAT;
        Self {
            uniform_buf,
            uniform_bg,
            mvec_uniform_bg,
            resolve_bgl,
            rcas_bgl,
            mvec_io_bgl,
            resolve_pipeline,
            mvec_pipeline,
            rcas_shader,
            rcas_layout,
            rcas_pipelines: HashMap::new(),
            sampler,
            targets: None,
            ping: false,
            history_valid: false,
            prev_view_proj: None,
        }
    }

    pub fn reset_history(&mut self) {
        self.history_valid = false;
        self.prev_view_proj = None;
    }

    fn ensure_rcas_pipeline(&mut self, device: &wgpu::Device, target_format: wgpu::TextureFormat) {
        if self.rcas_pipelines.contains_key(&target_format) {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-rcas-pipe"),
            layout: Some(&self.rcas_layout),
            vertex: wgpu::VertexState {
                module: &self.rcas_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.rcas_shader,
                entry_point: Some("fs_rcas_present"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        self.rcas_pipelines.insert(target_format, pipe);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        render_w: u32,
        render_h: u32,
        out_w: u32,
        out_h: u32,
        depth_view: &wgpu::TextureView,
        depth_generation: u64,
    ) {
        let rw = render_w.max(1);
        let rh = render_h.max(1);
        let ow = out_w.max(1);
        let oh = out_h.max(1);
        let dims_match = self.targets.as_ref().is_some_and(|t| {
            t.render_w == rw
                && t.render_h == rh
                && t.out_w == ow
                && t.out_h == oh
                && t.depth_generation == depth_generation
        });
        if dims_match {
            return;
        }
        let size_changed = self
            .targets
            .as_ref()
            .is_none_or(|t| t.render_w != rw || t.render_h != rh || t.out_w != ow || t.out_h != oh);
        if size_changed {
            self.reset_history();
        }

        let make_tex = |label: &str, w: u32, h: u32| {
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
                format: HDR_COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let input_tex = make_tex("zulvox-tsr-input", rw, rh);
        let history_a = make_tex("zulvox-tsr-hist-a", ow, oh);
        let history_b = make_tex("zulvox-tsr-hist-b", ow, oh);
        let dlss_mvec_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-dlss-mvec"),
            size: wgpu::Extent3d {
                width: rw,
                height: rh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let dlss_out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-dlss-out"),
            size: wgpu::Extent3d {
                width: ow,
                height: oh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let input_view = input_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let history_a_view = history_a.create_view(&wgpu::TextureViewDescriptor::default());
        let history_b_view = history_b.create_view(&wgpu::TextureViewDescriptor::default());
        let dlss_mvec_view = dlss_mvec_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let dlss_out_view = dlss_out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let make_resolve_bg = |label: &str, hist_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&input_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(hist_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            })
        };
        let make_rcas_bg = |label: &str, resolved_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.rcas_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(resolved_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            })
        };

        let resolve_a_to_b_bg = make_resolve_bg("zulvox-tsr-a2b-bg", &history_a_view);
        let resolve_b_to_a_bg = make_resolve_bg("zulvox-tsr-b2a-bg", &history_b_view);
        let rcas_a_bg = make_rcas_bg("zulvox-rcas-a-bg", &history_a_view);
        let rcas_b_bg = make_rcas_bg("zulvox-rcas-b-bg", &history_b_view);
        let dlss_rcas_bg = make_rcas_bg("zulvox-dlss-rcas-bg", &dlss_out_view);
        let mvec_io_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-dlss-mvec-io-bg"),
            layout: &self.mvec_io_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dlss_mvec_view),
                },
            ],
        });

        self.targets = Some(UpscalerTargets {
            render_w: rw,
            render_h: rh,
            out_w: ow,
            out_h: oh,
            depth_generation,
            _input_tex: input_tex,
            input_view,
            _history_a: history_a,
            history_a_view,
            _history_b: history_b,
            history_b_view,
            dlss_mvec_tex,
            dlss_out_tex,
            dlss_out_view,
            dlss_out_was_sampled: false,
            mvec_io_bg,
            dlss_rcas_bg,
            resolve_a_to_b_bg,
            resolve_b_to_a_bg,
            rcas_a_bg,
            rcas_b_bg,
        });
    }

    pub fn dlss_mvec_tex(&self) -> Option<&wgpu::Texture> {
        self.targets.as_ref().map(|t| &t.dlss_mvec_tex)
    }

    pub fn dlss_out_tex(&self) -> Option<&wgpu::Texture> {
        self.targets.as_ref().map(|t| &t.dlss_out_tex)
    }

    pub fn dlss_out_view(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.dlss_out_view)
    }

    pub fn dlss_out_was_sampled(&self) -> bool {
        self.targets
            .as_ref()
            .is_some_and(|t| t.dlss_out_was_sampled)
    }

    pub fn mark_dlss_out_sampled(&mut self) {
        if let Some(ref mut t) = self.targets {
            t.dlss_out_was_sampled = true;
        }
    }

    pub fn mark_dlss_frame_done(&mut self, unjittered_view_proj: Mat4) {
        self.history_valid = true;
        self.prev_view_proj = Some(unjittered_view_proj);
    }

    pub fn has_history(&self) -> bool {
        self.history_valid && self.prev_view_proj.is_some()
    }

    pub fn encode_dlss_motion_vectors(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        unjittered_view_proj: Mat4,
        prev_view_proj: Mat4,
        jitter_ndc: [f32; 2],
        history_valid: bool,
    ) {
        let Some(targets) = self.targets.as_ref() else {
            return;
        };
        let uniforms = TsrUniforms {
            inv_view_proj: unjittered_view_proj.inverse().to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            dims: [
                targets.render_w as f32,
                targets.render_h as f32,
                targets.out_w as f32,
                targets.out_h as f32,
            ],
            params: [
                TSR_STEADY_ALPHA,
                RCAS_SHARPNESS,
                TSR_VARIANCE_GAMMA,
                if history_valid { 1.0 } else { 0.0 },
            ],
            jitter_ndc: [jitter_ndc[0], jitter_ndc[1], 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("zulvox-dlss-mvec-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.mvec_pipeline);
        cpass.set_bind_group(0, &self.mvec_uniform_bg, &[]);
        cpass.set_bind_group(1, &targets.mvec_io_bg, &[]);
        cpass.dispatch_workgroups(
            targets.render_w.div_ceil(8),
            targets.render_h.div_ceil(8),
            1,
        );
    }

    pub fn encode_rcas_from_dlss(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        unjittered_view_proj: Mat4,
    ) {
        self.ensure_rcas_pipeline(device, target_format);
        let Some(targets) = self.targets.as_mut() else {
            return;
        };
        let uniforms = TsrUniforms {
            inv_view_proj: unjittered_view_proj.inverse().to_cols_array_2d(),
            prev_view_proj: unjittered_view_proj.to_cols_array_2d(),
            dims: [
                targets.render_w as f32,
                targets.render_h as f32,
                targets.out_w as f32,
                targets.out_h as f32,
            ],
            params: [1.0, 0.0, TSR_VARIANCE_GAMMA, 0.0],
            jitter_ndc: [0.0, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let rcas_pipe = &self.rcas_pipelines[&target_format];
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-dlss-present-pass"),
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
            pass.set_pipeline(rcas_pipe);
            pass.set_bind_group(0, &self.uniform_bg, &[]);
            pass.set_bind_group(1, &targets.dlss_rcas_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        targets.dlss_out_was_sampled = true;
        self.history_valid = true;
        self.prev_view_proj = Some(unjittered_view_proj);
    }

    pub fn input_view(&self) -> &wgpu::TextureView {
        &self
            .targets
            .as_ref()
            .expect("ensure_targets must be called before input_view")
            .input_view
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_resolve_and_present(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        unjittered_view_proj: Mat4,
        jitter_ndc: [f32; 2],
        temporal_enabled: bool,
    ) {
        self.ensure_rcas_pipeline(device, target_format);
        let targets = self
            .targets
            .as_ref()
            .expect("ensure_targets must be called before encode_resolve_and_present");

        let use_history = temporal_enabled && self.history_valid && self.prev_view_proj.is_some();
        let prev_vp = self.prev_view_proj.unwrap_or(unjittered_view_proj);
        let alpha = if use_history { TSR_STEADY_ALPHA } else { 1.0 };

        let uniforms = TsrUniforms {
            inv_view_proj: unjittered_view_proj.inverse().to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            dims: [
                targets.render_w as f32,
                targets.render_h as f32,
                targets.out_w as f32,
                targets.out_h as f32,
            ],
            params: [
                alpha,
                RCAS_SHARPNESS,
                TSR_VARIANCE_GAMMA,
                if use_history { 1.0 } else { 0.0 },
            ],
            jitter_ndc: [jitter_ndc[0], jitter_ndc[1], 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let (dst_view, resolve_bg, rcas_bg) = if !self.ping {
            (
                &targets.history_b_view,
                &targets.resolve_a_to_b_bg,
                &targets.rcas_b_bg,
            )
        } else {
            (
                &targets.history_a_view,
                &targets.resolve_b_to_a_bg,
                &targets.rcas_a_bg,
            )
        };

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-tsr-resolve-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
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
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &self.uniform_bg, &[]);
            pass.set_bind_group(1, resolve_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        let rcas_pipe = &self.rcas_pipelines[&target_format];
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-rcas-present-pass"),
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
            pass.set_pipeline(rcas_pipe);
            pass.set_bind_group(0, &self.uniform_bg, &[]);
            pass.set_bind_group(1, rcas_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.ping = !self.ping;
        self.history_valid = temporal_enabled;
        self.prev_view_proj = Some(unjittered_view_proj);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_uv_sign_cancels_projection_shift() {
        let j = halton_jitter_ndc(1, 1280, 720);
        assert!(j[0].abs() <= 1.0 / 1280.0 + 1e-6);
        assert!(j[1].abs() <= 1.0 / 720.0 + 1e-6);
        // Positive NDC translation (+j[0], +j[1]) moves feature in UV to (+j[0]*0.5, -j[1]*0.5).
        assert!(TSR_SHADER_WGSL.contains("in.uv + jitter_uv"));
        assert!(TSR_SHADER_WGSL.contains("sample_history_catmull_rom"));
        assert!(RCAS_SHADER_WGSL.contains("u.params.w < 0.5"));
    }

    #[test]
    fn upscaler_shaders_validate_with_naga_wgpu() {
        let instance = crate::create_wgpu_instance();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
        else {
            return;
        };
        let Ok((device, _queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("zulvox-upscaler-test-dev"),
                ..Default::default()
            }))
        else {
            return;
        };
        for (name, src) in [
            ("TSR_SHADER_WGSL", TSR_SHADER_WGSL),
            ("RCAS_SHADER_WGSL", RCAS_SHADER_WGSL),
            ("MVEC_SHADER_WGSL", MVEC_SHADER_WGSL),
        ] {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            if let Some(err) = pollster::block_on(scope.pop()) {
                panic!("{name} WGSL validation failed: {err}");
            }
        }
    }

    #[test]
    fn upscaler_handles_supersampling_and_subnative_without_validation_errors() {
        let instance = crate::create_wgpu_instance();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("zulvox-upscaler-supersample-dev"),
                ..Default::default()
            }))
        else {
            return;
        };

        let mut upscaler = TemporalUpscaler::new(&device);
        let out_w = 320u32;
        let out_h = 180u32;
        let out_fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("upscaler-test-out"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: out_fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        for (gen_id, (rw, rh)) in [(1u64, (640u32, 360u32)), (2u64, (160u32, 90u32))] {
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("upscaler-test-depth"),
                size: wgpu::Extent3d {
                    width: rw,
                    height: rh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            upscaler.ensure_targets(&device, rw, rh, out_w, out_h, &depth_view, gen_id);
            for frame in 0..3u64 {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("upscaler-test-enc"),
                });
                {
                    let _clear_color = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clear-in"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: upscaler.input_view(),
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.25,
                                    g: 0.5,
                                    b: 0.75,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                }
                {
                    let _clear_depth = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clear-depth"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0.5),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                }
                let jitter = halton_jitter_ndc(frame, rw, rh);
                upscaler.encode_resolve_and_present(
                    &device,
                    &queue,
                    &mut encoder,
                    &out_view,
                    out_fmt,
                    Mat4::IDENTITY,
                    jitter,
                    true,
                );
                queue.submit(std::iter::once(encoder.finish()));
            }
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "unexpected wgpu validation error for {rw}x{rh} -> {out_w}x{out_h}: {err:?}"
            );
        }
    }
}
