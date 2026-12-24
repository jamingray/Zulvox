use std::collections::HashMap;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;
use zulvox_contract::PostFxConfig;

pub const HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const HDR_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PostFxUniforms {
    /// Inverse camera view-projection matrix for world-position reconstruction from depth.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Camera view-projection matrix for reprojecting SSAO/SSR world samples.
    pub view_proj: [[f32; 4]; 4],
    /// `camera_pos.xyz, 1.0`
    pub camera_pos: [f32; 4],
    /// `threshold, knee, intensity, radius`
    pub bloom_params: [f32; 4],
    /// `exposure, vignette, contrast, saturation`
    pub grade_params: [f32; 4],
    /// `inv_src_w, inv_src_h, inv_bloom_w, inv_bloom_h`
    pub texel_params: [f32; 4],
    /// `chromatic_aberration, bloom_enabled, ssao_enabled, ssr_enabled`
    pub extra_params: [f32; 4],
    /// `radius, bias, intensity, samples`
    pub ssao_params: [f32; 4],
    /// `max_steps, max_distance, thickness, max_roughness`
    pub ssr_params: [f32; 4],
    /// `ssr_intensity, width, height, 0.0`
    pub ssr_extra: [f32; 4],
    /// Previous frame camera view-projection matrix for camera-velocity motion blur.
    pub prev_view_proj: [[f32; 4]; 4],
    /// `focus_distance, focus_range, max_blur, bokeh_samples`
    pub dof_params: [f32; 4],
    /// `intensity, samples, max_velocity, enabled_flag`
    pub mb_params: [f32; 4],
    /// `temperature, tint, lut_intensity, lut_size` (`v3.3.0`)
    pub lut_color_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PostFxUniforms>() == 368);

const FULLSCREEN_COMMON_WGSL: &str = r#"
struct PostFxUniforms {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    bloom_params: vec4<f32>,
    grade_params: vec4<f32>,
    texel_params: vec4<f32>,
    extra_params: vec4<f32>,
    ssao_params: vec4<f32>,
    ssr_params: vec4<f32>,
    ssr_extra: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    dof_params: vec4<f32>,
    mb_params: vec4<f32>,
    lut_color_params: vec4<f32>,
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

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let finite_x = (c.x == c.x) && (c.x <= 1e6) && (c.x >= -1e6);
    let finite_y = (c.y == c.y) && (c.y <= 1e6) && (c.y >= -1e6);
    let finite_z = (c.z == c.z) && (c.z <= 1e6) && (c.z >= -1e6);
    let sx = select(0.0, max(c.x, 0.0), finite_x);
    let sy = select(0.0, max(c.y, 0.0), finite_y);
    let sz = select(0.0, max(c.z, 0.0), finite_z);
    return min(vec3<f32>(sx, sy, sz), vec3<f32>(16.0));
}

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let sx = select(-1.0, 1.0, v.x >= 0.0);
        let sy = select(-1.0, 1.0, v.y >= 0.0);
        let ox = (1.0 - abs(v.y)) * sx;
        let oy = (1.0 - abs(v.x)) * sy;
        v.x = ox;
        v.y = oy;
    }
    return normalize(v);
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32, inv_vp: mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = inv_vp * ndc;
    let inv_w = select(1.0, 1.0 / wp.w, abs(wp.w) > 1e-6);
    return wp.xyz * inv_w;
}
"#;

fn bloom_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_src: texture_2d<f32>;
@group(1) @binding(1)
var s_linear: sampler;

fn extract_bloom(col: vec3<f32>) -> vec3<f32> {{
    let br = max(col.r, max(col.g, col.b));
    let threshold = max(pfx.bloom_params.x, 0.0);
    let knee = max(pfx.bloom_params.y, 0.0001);
    var soft = br - threshold + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 0.00001);
    let contrib = max(soft, br - threshold) / max(br, 0.00001);
    return col * max(contrib, 0.0);
}}

@fragment
fn fs_prefilter(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let d = pfx.texel_params.xy * 0.5;
    let c0 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>(-d.x, -d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c1 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>( d.x, -d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c2 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>(-d.x,  d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c3 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>( d.x,  d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let avg = (c0 + c1 + c2 + c3) * 0.25;
    return vec4<f32>(extract_bloom(avg), 1.0);
}}

@fragment
fn fs_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let d = pfx.texel_params.zw * 0.5;
    let center = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c0 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>(-d.x, -d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c1 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>( d.x, -d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c2 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>(-d.x,  d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    let c3 = sanitize_hdr(textureSample(t_src, s_linear, clamp(in.uv + vec2<f32>( d.x,  d.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
    return vec4<f32>(center * 0.5 + (c0 + c1 + c2 + c3) * 0.125, 1.0);
}}

fn gaussian_blur(uv: vec2<f32>, step: vec2<f32>) -> vec3<f32> {{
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
}}

@fragment
fn fs_blur_h(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let radius = max(pfx.bloom_params.w, 0.25);
    let step = vec2<f32>(pfx.texel_params.z * radius, 0.0);
    return vec4<f32>(gaussian_blur(in.uv, step), 1.0);
}}

@fragment
fn fs_blur_v(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let radius = max(pfx.bloom_params.w, 0.25);
    let step = vec2<f32>(0.0, pfx.texel_params.w * radius);
    return vec4<f32>(gaussian_blur(in.uv, step), 1.0);
}}
"#
    )
}

fn ssao_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_normal_rough: texture_2d<f32>;
@group(1) @binding(1)
var t_depth: texture_depth_2d;

@fragment
fn fs_ssao(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let full_dim = vec2<i32>(max(i32(pfx.ssr_extra.y), 1), max(i32(pfx.ssr_extra.z), 1));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let nr = textureLoad(t_normal_rough, coord, 0);
    let depth = textureLoad(t_depth, coord, 0);
    if (nr.b < 0.0 || depth >= 0.99999) {{
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }}

    let sample_uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(full_dim);
    let world_pos = reconstruct_world_pos(sample_uv, depth, pfx.inv_view_proj);
    let n = oct_decode(nr.xy);

    let radius = max(pfx.ssao_params.x, 0.05);
    let bias = max(pfx.ssao_params.y, 0.002);
    let intensity = max(pfx.ssao_params.z, 0.0);
    let samples = clamp(i32(round(pfx.ssao_params.w)), 8, 32);

    // Deterministic interleaved-gradient angle per pixel avoids banding without temporal jitter.
    let ign = fract(52.9829189 * fract(dot(floor(in.clip_pos.xy), vec2<f32>(0.06711056, 0.00583715))));
    let rot_ang = ign * 6.2831853;
    let ca = cos(rot_ang);
    let sa = sin(rot_ang);
    let up_h = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.99);
    let t0 = normalize(cross(up_h, n));
    let b0 = cross(n, t0);
    let t = t0 * ca + b0 * sa;
    let b = -t0 * sa + b0 * ca;

    var occ = 0.0;
    for (var i = 0; i < 32; i = i + 1) {{
        if (i >= samples) {{
            break;
        }}
        let fi = (f32(i) + 0.5) / f32(samples);
        let phi = f32(i) * 2.39996323 + rot_ang;
        let z_dir = 0.18 + 0.82 * fract(f32(i) * 0.61803398875 + 0.25);
        let r_xy = sqrt(max(1.0 - z_dir * z_dir, 0.0));
        let dir_ws = normalize(t * (cos(phi) * r_xy) + b * (sin(phi) * r_xy) + n * z_dir);
        let scale = mix(0.18, 1.0, fi * fi);
        let sample_pos = world_pos + n * bias + dir_ws * (radius * scale);

        let clip = pfx.view_proj * vec4<f32>(sample_pos, 1.0);
        if (clip.w <= 1e-4) {{
            continue;
        }}
        let s_ndc = clip.xyz / clip.w;
        let s_uv = vec2<f32>(s_ndc.x * 0.5 + 0.5, 0.5 - s_ndc.y * 0.5);
        if (s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0 || s_ndc.z < 0.0 || s_ndc.z > 1.0) {{
            continue;
        }}
        let s_coord = clamp(vec2<i32>(s_uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
        let s_nr = textureLoad(t_normal_rough, s_coord, 0);
        if (s_nr.b < 0.0) {{
            continue;
        }}
        let s_depth = textureLoad(t_depth, s_coord, 0);
        let s_pos = reconstruct_world_pos(
            (vec2<f32>(s_coord) + vec2<f32>(0.5)) / vec2<f32>(full_dim),
            s_depth,
            pfx.inv_view_proj,
        );
        let sample_dist = length(sample_pos - pfx.camera_pos.xyz);
        let scene_dist = length(s_pos - pfx.camera_pos.xyz);
        let delta = sample_dist - scene_dist;
        if (delta > bias && delta < radius * 2.5) {{
            let range_w = smoothstep(radius * 2.5, radius * 0.4, delta);
            occ = occ + range_w;
        }}
    }}

    let ao = clamp(1.0 - (occ / f32(samples)) * intensity * 1.45, 0.18, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}}
"#
    )
}

fn ssao_blur_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_ssao_raw: texture_2d<f32>;
@group(1) @binding(1)
var t_normal_rough: texture_2d<f32>;
@group(1) @binding(2)
var t_depth: texture_depth_2d;

@fragment
fn fs_ssao_blur(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let full_dim = vec2<i32>(max(i32(pfx.ssr_extra.y), 1), max(i32(pfx.ssr_extra.z), 1));
    let half_dim = vec2<i32>(textureDimensions(t_ssao_raw, 0));
    let h_center = clamp(vec2<i32>(in.uv * vec2<f32>(half_dim)), vec2<i32>(0), half_dim - vec2<i32>(1));
    let f_center = clamp(vec2<i32>(in.uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));

    let c_nr = textureLoad(t_normal_rough, f_center, 0);
    let c_depth = textureLoad(t_depth, f_center, 0);
    if (c_nr.b < 0.0 || c_depth >= 0.99999) {{
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }}
    let c_uv = (vec2<f32>(f_center) + vec2<f32>(0.5)) / vec2<f32>(full_dim);
    let c_pos = reconstruct_world_pos(c_uv, c_depth, pfx.inv_view_proj);
    let c_dist = length(c_pos - pfx.camera_pos.xyz);
    let c_n = oct_decode(c_nr.xy);
    let depth_sigma = max(pfx.ssao_params.x * 0.55, 0.12);

    var sum = 0.0;
    var wsum = 0.0;
    for (var oy = -2; oy <= 2; oy = oy + 1) {{
        for (var ox = -2; ox <= 2; ox = ox + 1) {{
            let hc = clamp(h_center + vec2<i32>(ox, oy), vec2<i32>(0), half_dim - vec2<i32>(1));
            let tap_uv = (vec2<f32>(hc) + vec2<f32>(0.5)) / vec2<f32>(half_dim);
            let fc = clamp(vec2<i32>(tap_uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
            let t_nr = textureLoad(t_normal_rough, fc, 0);
            if (t_nr.b < 0.0) {{
                continue;
            }}
            let tap_z = textureLoad(t_depth, fc, 0);
            let t_pos = reconstruct_world_pos(
                (vec2<f32>(fc) + vec2<f32>(0.5)) / vec2<f32>(full_dim),
                tap_z,
                pfx.inv_view_proj,
            );
            let t_dist = length(t_pos - pfx.camera_pos.xyz);
            let t_n = oct_decode(t_nr.xy);

            let spatial_w = exp(-f32(ox * ox + oy * oy) * 0.22);
            let depth_w = exp(-abs(t_dist - c_dist) / depth_sigma);
            let norm_w = pow(max(dot(c_n, t_n), 0.0), 8.0);
            let w = spatial_w * depth_w * norm_w;
            sum = sum + textureLoad(t_ssao_raw, hc, 0).r * w;
            wsum = wsum + w;
        }}
    }}
    let ao = select(1.0, sum / max(wsum, 1e-5), wsum > 1e-5);
    return vec4<f32>(ao, ao, ao, 1.0);
}}
"#
    )
}

fn ssr_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_hdr: texture_2d<f32>;
@group(1) @binding(1)
var t_normal_rough: texture_2d<f32>;
@group(1) @binding(2)
var t_depth: texture_depth_2d;
@group(1) @binding(3)
var s_linear: sampler;

@fragment
fn fs_ssr(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let full_dim = vec2<i32>(max(i32(pfx.ssr_extra.y), 1), max(i32(pfx.ssr_extra.z), 1));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let nr = textureLoad(t_normal_rough, coord, 0);
    let depth = textureLoad(t_depth, coord, 0);
    let roughness = nr.b;
    let metallic = clamp(nr.a, 0.0, 1.0);
    let max_roughness = max(pfx.ssr_params.w, 0.01);
    if (roughness < 0.0 || roughness >= max_roughness || depth >= 0.99999) {{
        return vec4<f32>(0.0);
    }}

    let sample_uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(full_dim);
    let world_pos = reconstruct_world_pos(sample_uv, depth, pfx.inv_view_proj);
    let n = oct_decode(nr.xy);
    let v = normalize(pfx.camera_pos.xyz - world_pos);
    let refl_dir = normalize(reflect(-v, n));
    // Rays pointing back toward the camera reflect behind-camera space missing from the depth buffer.
    let cam_facing = dot(refl_dir, v);
    let back_fade = 1.0 - smoothstep(-0.15, 0.25, cam_facing);
    if (back_fade <= 0.001) {{
        return vec4<f32>(0.0);
    }}

    let max_steps = clamp(i32(round(pfx.ssr_params.x)), 4, 64);
    let max_dist = max(pfx.ssr_params.y, 0.5);
    let thickness = max(pfx.ssr_params.z, 0.02);
    let ray_start = world_pos + n * 0.015;

    var prev_t = 0.0;
    var was_behind = false;
    var hit_found = false;
    var hit_uv = vec2<f32>(0.0);
    var hit_t = 0.0;

    for (var i = 0; i < 64; i = i + 1) {{
        if (i >= max_steps) {{
            break;
        }}
        let u = f32(i + 1) / f32(max_steps);
        let curr_t = max_dist * (0.04 * u + 0.96 * u * u);
        let local_step = max(curr_t - prev_t, 0.02);
        let coarse_thick = max(thickness * 1.4, local_step * 1.6);

        let p = ray_start + refl_dir * curr_t;
        let clip = pfx.view_proj * vec4<f32>(p, 1.0);
        if (clip.w <= 1e-4) {{
            break;
        }}
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {{
            break;
        }}
        let sc = clamp(vec2<i32>(uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
        let s_nr = textureLoad(t_normal_rough, sc, 0);
        if (s_nr.b >= 0.0) {{
            let s_depth = textureLoad(t_depth, sc, 0);
            let s_pos = reconstruct_world_pos(
                (vec2<f32>(sc) + vec2<f32>(0.5)) / vec2<f32>(full_dim),
                s_depth,
                pfx.inv_view_proj,
            );
            let ray_dist_cam = length(p - pfx.camera_pos.xyz);
            let scene_dist_cam = length(s_pos - pfx.camera_pos.xyz);
            let diff = ray_dist_cam - scene_dist_cam;
            let not_self = !(sc.x == coord.x && sc.y == coord.y)
                && length(s_pos - world_pos) > 0.025
                && dot(s_pos - world_pos, n) > 0.015
                && dot(oct_decode(s_nr.xy), refl_dir) < 0.35;
            if (diff > 0.0 && not_self && (!was_behind || diff < coarse_thick)) {{
                // 5-step binary refinement between prev_t and curr_t.
                var lo = prev_t;
                var hi = curr_t;
                for (var b = 0; b < 5; b = b + 1) {{
                    let mid = 0.5 * (lo + hi);
                    let mp = ray_start + refl_dir * mid;
                    let mclip = pfx.view_proj * vec4<f32>(mp, 1.0);
                    if (mclip.w <= 1e-4) {{
                        hi = mid;
                        continue;
                    }}
                    let mndc = mclip.xyz / mclip.w;
                    let muv = vec2<f32>(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
                    if (muv.x < 0.0 || muv.x > 1.0 || muv.y < 0.0 || muv.y > 1.0) {{
                        hi = mid;
                        continue;
                    }}
                    let msc = clamp(vec2<i32>(muv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
                    let mnr = textureLoad(t_normal_rough, msc, 0);
                    let mdepth = textureLoad(t_depth, msc, 0);
                    let mpos = reconstruct_world_pos(
                        (vec2<f32>(msc) + vec2<f32>(0.5)) / vec2<f32>(full_dim),
                        mdepth,
                        pfx.inv_view_proj,
                    );
                    let mdiff = length(mp - pfx.camera_pos.xyz) - length(mpos - pfx.camera_pos.xyz);
                    let m_not_self = !(msc.x == coord.x && msc.y == coord.y)
                        && length(mpos - world_pos) > 0.025
                        && dot(mpos - world_pos, n) > 0.015;
                    if (mnr.b >= 0.0 && mdiff > 0.0 && m_not_self) {{
                        hi = mid;
                    }} else {{
                        lo = mid;
                    }}
                }}
                let hp = ray_start + refl_dir * hi;
                let hclip = pfx.view_proj * vec4<f32>(hp, 1.0);
                if (hclip.w > 1e-4) {{
                    let hndc = hclip.xyz / hclip.w;
                    let huv = vec2<f32>(hndc.x * 0.5 + 0.5, 0.5 - hndc.y * 0.5);
                    if (huv.x >= 0.0 && huv.x <= 1.0 && huv.y >= 0.0 && huv.y <= 1.0) {{
                        let hsc = clamp(vec2<i32>(huv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
                        let hnr = textureLoad(t_normal_rough, hsc, 0);
                        let hdepth = textureLoad(t_depth, hsc, 0);
                        let hpos = reconstruct_world_pos(
                            (vec2<f32>(hsc) + vec2<f32>(0.5)) / vec2<f32>(full_dim),
                            hdepth,
                            pfx.inv_view_proj,
                        );
                        let hdiff = length(hp - pfx.camera_pos.xyz) - length(hpos - pfx.camera_pos.xyz);
                        let h_n = oct_decode(hnr.xy);
                        let h_not_self = !(hsc.x == coord.x && hsc.y == coord.y)
                            && length(hpos - world_pos) > 0.025
                            && dot(hpos - world_pos, n) > 0.015
                            && dot(h_n, refl_dir) < 0.35;
                        let plane_pen = dot(hpos - hp, h_n);
                        let within_thick = hdiff < max(thickness * 1.8, local_step * 0.75)
                            || (plane_pen > -0.05
                                && plane_pen < max(thickness, 0.25)
                                && hdiff < max(thickness * 6.0, local_step * 3.0));
                        if (hnr.b >= 0.0 && h_not_self && hdiff > -0.08 && within_thick) {{
                            hit_found = true;
                            hit_uv = huv;
                            hit_t = hi;
                        }}
                    }}
                }}
                if (hit_found) {{
                    break;
                }}
            }}
            was_behind = diff > 0.0;
        }} else {{
            was_behind = false;
        }}
        prev_t = curr_t;
    }}

    if (!hit_found) {{
        return vec4<f32>(0.0);
    }}

    let hit_coord = clamp(vec2<i32>(hit_uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let hit_center_depth = textureLoad(t_depth, hit_coord, 0);
    let r2 = roughness * roughness;
    let mip_lod = clamp(r2 * 3.0, 0.0, 3.0);
    let disk_spread = r2 * 0.012;
    let vogel = array<vec2<f32>, 5>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.45, 0.0),
        vec2<f32>(-0.33, 0.52),
        vec2<f32>(0.07, -0.78),
        vec2<f32>(0.68, 0.61),
    );
    var refl_acc = vec3<f32>(0.0);
    var refl_wsum = 0.0;
    let depth_rej = max(hit_center_depth * 0.04, 0.002);
    for (var ti = 0; ti < 5; ti = ti + 1) {{
        let tap_uv = clamp(hit_uv + vogel[ti] * disk_spread, vec2<f32>(0.0), vec2<f32>(1.0));
        let tap_c = clamp(vec2<i32>(tap_uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
        let tap_d = textureLoad(t_depth, tap_c, 0);
        let dw = select(0.0, 1.0, abs(tap_d - hit_center_depth) <= depth_rej || ti == 0);
        if (dw > 0.0) {{
            refl_acc = refl_acc + sanitize_hdr(textureSampleLevel(t_hdr, s_linear, tap_uv, mip_lod).rgb) * dw;
            refl_wsum = refl_wsum + dw;
        }}
    }}
    let refl_col = refl_acc / max(refl_wsum, 1.0);
    let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    let edge_fade = smoothstep(0.0, 0.1, edge);
    let rough_fade = 1.0 - smoothstep(0.0, max_roughness, roughness);
    let dist_fade = 1.0 - smoothstep(max_dist * 0.65, max_dist, hit_t);
    let f0 = mix(0.04, 0.92, metallic);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - ndotv, 5.0);
    let conf = clamp(edge_fade * rough_fade * dist_fade * back_fade * fresnel, 0.0, 1.0);
    return vec4<f32>(refl_col, conf);
}}
"#
    )
}

fn composite_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_hdr: texture_2d<f32>;
@group(1) @binding(1)
var t_bloom: texture_2d<f32>;
@group(1) @binding(2)
var t_ssao: texture_2d<f32>;
@group(1) @binding(3)
var t_ssr: texture_2d<f32>;
@group(1) @binding(4)
var s_linear: sampler;
@group(1) @binding(5)
var t_lut3d: texture_3d<f32>;

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {{
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}}

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let centered = in.uv - vec2<f32>(0.5);
    let ca = max(pfx.extra_params.x, 0.0);
    let shift = centered * ca * 0.012;
    let r = textureSample(t_hdr, s_linear, clamp(in.uv + shift, vec2<f32>(0.0), vec2<f32>(1.0))).r;
    let g = textureSample(t_hdr, s_linear, in.uv).g;
    let b = textureSample(t_hdr, s_linear, clamp(in.uv - shift, vec2<f32>(0.0), vec2<f32>(1.0))).b;
    var hdr = max(vec3<f32>(r, g, b), vec3<f32>(0.0));
    let finite = (hdr.x == hdr.x) && (hdr.y == hdr.y) && (hdr.z == hdr.z);
    hdr = select(vec3<f32>(0.0), hdr, finite);

    let ssao_raw = textureSample(t_ssao, s_linear, in.uv).r;
    let ssr_sample = textureSample(t_ssr, s_linear, in.uv);
    let bloom = sanitize_hdr(textureSample(t_bloom, s_linear, in.uv).rgb);

    // Preserve bright emissive pixels (> 1.0 HDR) from SSAO darkening.
    let ssao_on = pfx.extra_params.z > 0.5;
    let hdr_luma = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
    let emissive_keep = smoothstep(0.9, 2.2, hdr_luma);
    let ao_factor = mix(select(1.0, clamp(ssao_raw, 0.0, 1.0), ssao_on), 1.0, emissive_keep);
    hdr = hdr * ao_factor;

    let ssr_on = pfx.extra_params.w > 0.5;
    let ssr_intensity = max(pfx.ssr_extra.x, 0.0);
    let ssr_w = select(0.0, clamp(ssr_sample.a * ssr_intensity, 0.0, 1.0), ssr_on);
    hdr = mix(hdr, sanitize_hdr(ssr_sample.rgb), ssr_w);

    let bloom_strength = max(pfx.bloom_params.z, 0.0) * pfx.extra_params.y;
    hdr = hdr + bloom * bloom_strength;

    hdr = hdr * max(pfx.grade_params.x, 0.0);
    let temp = pfx.lut_color_params.x;
    let tint = pfx.lut_color_params.y;
    hdr = max(hdr * vec3<f32>(1.0 + temp * 0.16, 1.0 - tint * 0.10, 1.0 - temp * 0.16), vec3<f32>(0.0));
    var col = aces_tonemap(hdr);

    let contrast = max(pfx.grade_params.z, 0.0);
    col = max((col - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5), vec3<f32>(0.0));

    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = max(pfx.grade_params.w, 0.0);
    col = max(mix(vec3<f32>(luma), col, sat), vec3<f32>(0.0));

    let lut_w = clamp(pfx.lut_color_params.z, 0.0, 1.0);
    if (lut_w > 0.001) {{
        let sz = max(pfx.lut_color_params.w, 2.0);
        let scale = (sz - 1.0) / sz;
        let offset = 0.5 / sz;
        let lut_uv = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)) * scale + vec3<f32>(offset);
        let graded = textureSampleLevel(t_lut3d, s_linear, lut_uv, 0.0).rgb;
        col = mix(col, graded, lut_w);
    }}

    let vignette = clamp(pfx.grade_params.y, 0.0, 1.0);
    let dist = length(centered * 2.0);
    let vig_mask = 1.0 - vignette * smoothstep(0.45, 1.45, dist);
    col = clamp(col * vig_mask, vec3<f32>(0.0), vec3<f32>(1.0));
    let ign = fract(52.9829189 * fract(dot(in.clip_pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    col = clamp(col + (ign - 0.5) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(col, 1.0);
}}

@fragment
fn fs_combine_hdr(in: FullscreenOut) -> @location(0) vec4<f32> {{
    var hdr = max(textureSample(t_hdr, s_linear, in.uv).rgb, vec3<f32>(0.0));
    let finite = (hdr.x == hdr.x) && (hdr.y == hdr.y) && (hdr.z == hdr.z);
    hdr = select(vec3<f32>(0.0), hdr, finite);

    let ssao_raw = textureSample(t_ssao, s_linear, in.uv).r;
    let ssr_sample = textureSample(t_ssr, s_linear, in.uv);
    let bloom = sanitize_hdr(textureSample(t_bloom, s_linear, in.uv).rgb);

    // Preserve bright emissive pixels (> 1.0 HDR) from SSAO darkening.
    let ssao_on = pfx.extra_params.z > 0.5;
    let hdr_luma = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
    let emissive_keep = smoothstep(0.9, 2.2, hdr_luma);
    let ao_factor = mix(select(1.0, clamp(ssao_raw, 0.0, 1.0), ssao_on), 1.0, emissive_keep);
    hdr = hdr * ao_factor;

    let ssr_on = pfx.extra_params.w > 0.5;
    let ssr_intensity = max(pfx.ssr_extra.x, 0.0);
    let ssr_w = select(0.0, clamp(ssr_sample.a * ssr_intensity, 0.0, 1.0), ssr_on);
    hdr = mix(hdr, sanitize_hdr(ssr_sample.rgb), ssr_w);

    let bloom_strength = max(pfx.bloom_params.z, 0.0) * pfx.extra_params.y;
    hdr = hdr + bloom * bloom_strength;
    return vec4<f32>(sanitize_hdr(hdr), 1.0);
}}
"#
    )
}

fn dof_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_post_hdr: texture_2d<f32>;
@group(1) @binding(1)
var t_depth: texture_depth_2d;
@group(1) @binding(2)
var s_linear: sampler;

fn depth_to_cam_dist(uv: vec2<f32>, depth: f32) -> f32 {{
    if (depth >= 0.99999) {{
        return pfx.dof_params.x + pfx.dof_params.y * 8.0 + 100.0;
    }}
    let wp = reconstruct_world_pos(uv, depth, pfx.inv_view_proj);
    return length(wp - pfx.camera_pos.xyz);
}}

fn signed_coc(dist: f32) -> f32 {{
    let focus_dist = max(pfx.dof_params.x, 0.1);
    let focus_range = max(pfx.dof_params.y, 0.05);
    let delta = dist - focus_dist;
    let mag = smoothstep(focus_range * 0.25, focus_range, abs(delta));
    return select(-mag, mag, delta >= 0.0);
}}

@fragment
fn fs_dof(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let full_dim = vec2<i32>(max(i32(pfx.ssr_extra.y), 1), max(i32(pfx.ssr_extra.z), 1));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let c_depth = textureLoad(t_depth, coord, 0);
    let c_dist = depth_to_cam_dist(in.uv, c_depth);
    let c_coc = signed_coc(c_dist);
    let c_abs = abs(c_coc);
    let center_col = sanitize_hdr(textureSampleLevel(t_post_hdr, s_linear, in.uv, 0.0).rgb);

    if (c_abs <= 0.005) {{
        return vec4<f32>(center_col, 1.0);
    }}

    let samples = clamp(i32(round(pfx.dof_params.w)), 8, 32);
    let max_blur_px = clamp(pfx.dof_params.z, 0.0, 24.0);
    let radius_uv = (c_abs * max_blur_px) * pfx.texel_params.xy;

    var acc = center_col;
    var wsum = 1.0;
    for (var i = 0; i < 32; i = i + 1) {{
        if (i >= samples) {{
            break;
        }}
        let r = sqrt((f32(i) + 0.5) / f32(samples));
        let theta = f32(i) * 2.39996323;
        let offset = vec2<f32>(cos(theta), sin(theta)) * r * radius_uv;
        let t_uv = clamp(in.uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
        let t_coord = clamp(vec2<i32>(t_uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
        let t_depth = textureLoad(t_depth, t_coord, 0);
        let t_dist = depth_to_cam_dist(t_uv, t_depth);
        let t_abs = abs(signed_coc(t_dist));

        // Guard against crisp foreground silhouettes bleeding halos onto blurred backgrounds.
        if (t_dist < c_dist - 0.15 && t_abs < max(c_abs * 0.5, 0.2)) {{
            continue;
        }}

        let t_col = sanitize_hdr(textureSampleLevel(t_post_hdr, s_linear, t_uv, 0.0).rgb);
        acc = acc + t_col;
        wsum = wsum + 1.0;
    }}

    return vec4<f32>(acc / max(wsum, 1.0), 1.0);
}}
"#
    )
}

fn cinematic_composite_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;

@group(1) @binding(0)
var t_color: texture_2d<f32>;
@group(1) @binding(1)
var t_depth: texture_depth_2d;
@group(1) @binding(2)
var s_linear: sampler;
@group(1) @binding(3)
var t_lut3d: texture_3d<f32>;

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {{
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}}

fn sample_rgb_ca(uv: vec2<f32>, shift: vec2<f32>) -> vec3<f32> {{
    let r = textureSampleLevel(t_color, s_linear, clamp(uv + shift, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
    let g = textureSampleLevel(t_color, s_linear, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).g;
    let b = textureSampleLevel(t_color, s_linear, clamp(uv - shift, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).b;
    return sanitize_hdr(vec3<f32>(r, g, b));
}}

@fragment
fn fs_cinematic_composite(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let centered = in.uv - vec2<f32>(0.5);
    let ca = max(pfx.extra_params.x, 0.0);
    let shift = centered * ca * 0.012;

    var hdr = sample_rgb_ca(in.uv, shift);
    if (pfx.mb_params.w > 0.5) {{
        let full_dim = vec2<i32>(max(i32(pfx.ssr_extra.y), 1), max(i32(pfx.ssr_extra.z), 1));
        let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), full_dim - vec2<i32>(1));
        let depth = textureLoad(t_depth, coord, 0);
        let is_sky = depth >= 0.99999;
        let wp = reconstruct_world_pos(in.uv, min(depth, 0.9995), pfx.inv_view_proj);
        let c_dist = length(wp - pfx.camera_pos.xyz);
        let prev_clip = pfx.prev_view_proj * vec4<f32>(wp, 1.0);
        if (prev_clip.w > 1e-4) {{
            let prev_ndc = prev_clip.xyz / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            var vel = (in.uv - prev_uv) * max(pfx.mb_params.x, 0.0);
            let max_vel = max(pfx.mb_params.z, 0.0);
            let vlen = length(vel);
            if (vlen > max_vel && vlen > 1e-6) {{
                vel = vel * (max_vel / vlen);
            }}
            if (length(vel) >= 0.0005) {{
                let samples = clamp(i32(round(pfx.mb_params.y)), 4, 16);
                var acc = vec3<f32>(0.0);
                var wsum = 0.0;
                for (var i = 0; i < 16; i = i + 1) {{
                    if (i >= samples) {{
                        break;
                    }}
                    let t = (f32(i) + 0.5) / f32(samples) - 0.5;
                    let tap_uv = clamp(in.uv + vel * t, vec2<f32>(0.0), vec2<f32>(1.0));
                    let t_coord = clamp(vec2<i32>(tap_uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
                    let t_depth = textureLoad(t_depth, t_coord, 0);
                    let t_is_sky = t_depth >= 0.99999;
                    let t_wp = reconstruct_world_pos(tap_uv, min(t_depth, 0.9995), pfx.inv_view_proj);
                    let t_dist = length(t_wp - pfx.camera_pos.xyz);
                    let depth_w = select(
                        1.0,
                        0.35 + 0.65 * exp(-abs(t_dist - c_dist) / max(c_dist * 0.5, 2.0)),
                        !is_sky && !t_is_sky,
                    );
                    acc = acc + sample_rgb_ca(tap_uv, shift) * depth_w;
                    wsum = wsum + depth_w;
                }}
                hdr = acc / max(wsum, 1e-5);
            }}
        }}
    }}

    hdr = hdr * max(pfx.grade_params.x, 0.0);
    let temp = pfx.lut_color_params.x;
    let tint = pfx.lut_color_params.y;
    hdr = max(hdr * vec3<f32>(1.0 + temp * 0.16, 1.0 - tint * 0.10, 1.0 - temp * 0.16), vec3<f32>(0.0));
    var col = aces_tonemap(hdr);

    let contrast = max(pfx.grade_params.z, 0.0);
    col = max((col - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5), vec3<f32>(0.0));

    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = max(pfx.grade_params.w, 0.0);
    col = max(mix(vec3<f32>(luma), col, sat), vec3<f32>(0.0));

    let lut_w = clamp(pfx.lut_color_params.z, 0.0, 1.0);
    if (lut_w > 0.001) {{
        let sz = max(pfx.lut_color_params.w, 2.0);
        let scale = (sz - 1.0) / sz;
        let offset = 0.5 / sz;
        let lut_uv = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)) * scale + vec3<f32>(offset);
        let graded = textureSampleLevel(t_lut3d, s_linear, lut_uv, 0.0).rgb;
        col = mix(col, graded, lut_w);
    }}

    let vignette = clamp(pfx.grade_params.y, 0.0, 1.0);
    let dist = length(centered * 2.0);
    let vig_mask = 1.0 - vignette * smoothstep(0.45, 1.45, dist);
    col = clamp(col * vig_mask, vec3<f32>(0.0), vec3<f32>(1.0));
    let ign = fract(52.9829189 * fract(dot(in.clip_pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    col = clamp(col + (ign - 0.5) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(col, 1.0);
}}
"#
    )
}

fn ssr_downsample_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;
@group(1) @binding(0)
var t_src: texture_2d<f32>;
@group(1) @binding(1)
var s_linear: sampler;

@fragment
fn fs_ssr_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let td = textureDimensions(t_src, 0);
    let dims = vec2<f32>(f32(max(td.x, 1u)), f32(max(td.y, 1u)));
    let inv = 0.5 / dims;
    let c0 = sanitize_hdr(textureSampleLevel(t_src, s_linear, in.uv + vec2<f32>(-inv.x, -inv.y), 0.0).rgb);
    let c1 = sanitize_hdr(textureSampleLevel(t_src, s_linear, in.uv + vec2<f32>( inv.x, -inv.y), 0.0).rgb);
    let c2 = sanitize_hdr(textureSampleLevel(t_src, s_linear, in.uv + vec2<f32>(-inv.x,  inv.y), 0.0).rgb);
    let c3 = sanitize_hdr(textureSampleLevel(t_src, s_linear, in.uv + vec2<f32>( inv.x,  inv.y), 0.0).rgb);
    return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
}}
"#
    )
}

fn fxaa_shader_wgsl() -> String {
    format!(
        r#"{FULLSCREEN_COMMON_WGSL}

@group(0) @binding(0)
var<uniform> pfx: PostFxUniforms;
@group(1) @binding(0)
var t_ldr: texture_2d<f32>;
@group(1) @binding(1)
var s_linear: sampler;

fn fxaa_luma(c: vec3<f32>) -> f32 {{
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}}

@fragment
fn fs_fxaa(in: FullscreenOut) -> @location(0) vec4<f32> {{
    let inv = pfx.texel_params.xy;
    let uv = in.uv;
    let rgb_m = textureSampleLevel(t_ldr, s_linear, uv, 0.0).rgb;
    let l_m = fxaa_luma(rgb_m);
    let l_n = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv + vec2<f32>(0.0, -inv.y), 0.0).rgb);
    let l_s = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv + vec2<f32>(0.0,  inv.y), 0.0).rgb);
    let l_w = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv + vec2<f32>(-inv.x, 0.0), 0.0).rgb);
    let l_e = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv + vec2<f32>( inv.x, 0.0), 0.0).rgb);

    let l_min = min(l_m, min(min(l_n, l_s), min(l_w, l_e)));
    let l_max = max(l_m, max(max(l_n, l_s), max(l_w, l_e)));
    let l_range = l_max - l_min;
    if (l_range < max(0.0312, l_max * 0.125)) {{
        return vec4<f32>(rgb_m, 1.0);
    }}

    let l_nw = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv + vec2<f32>(-inv.x, -inv.y), 0.0).rgb);
    let l_ne = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv + vec2<f32>( inv.x, -inv.y), 0.0).rgb);
    let l_sw = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv + vec2<f32>(-inv.x,  inv.y), 0.0).rgb);
    let l_se = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv + vec2<f32>( inv.x,  inv.y), 0.0).rgb);

    let edge_h = abs(-2.0 * l_w + l_nw + l_sw) + abs(-2.0 * l_m + l_n + l_s) * 2.0 + abs(-2.0 * l_e + l_ne + l_se);
    let edge_v = abs(-2.0 * l_n + l_nw + l_ne) + abs(-2.0 * l_m + l_w + l_e) * 2.0 + abs(-2.0 * l_s + l_sw + l_se);
    let is_horz = edge_h >= edge_v;

    let step_len = select(inv.x, inv.y, is_horz);
    let l_1 = select(l_w, l_n, is_horz);
    let l_2 = select(l_e, l_s, is_horz);
    let g_1 = l_1 - l_m;
    let g_2 = l_2 - l_m;
    let is_1_steep = abs(g_1) >= abs(g_2);
    let grad_scaled = 0.25 * max(abs(g_1), abs(g_2));
    var signed_step = select(step_len, -step_len, is_1_steep);
    var l_avg = 0.5 * (select(l_2, l_1, is_1_steep) + l_m);

    var cur_uv = uv;
    if (is_horz) {{
        cur_uv.y = cur_uv.y + signed_step * 0.5;
    }} else {{
        cur_uv.x = cur_uv.x + signed_step * 0.5;
    }}
    let off = select(vec2<f32>(0.0, inv.y), vec2<f32>(inv.x, 0.0), is_horz);
    var uv1 = cur_uv - off;
    var uv2 = cur_uv + off;
    var done1 = false;
    var done2 = false;
    var le1 = 0.0;
    var le2 = 0.0;
    for (var i = 0; i < 8; i = i + 1) {{
        if (!done1) {{
            le1 = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv1, 0.0).rgb) - l_avg;
            done1 = abs(le1) >= grad_scaled;
            if (!done1) {{ uv1 = uv1 - off * 1.5; }}
        }}
        if (!done2) {{
            le2 = fxaa_luma(textureSampleLevel(t_ldr, s_linear, uv2, 0.0).rgb) - l_avg;
            done2 = abs(le2) >= grad_scaled;
            if (!done2) {{ uv2 = uv2 + off * 1.5; }}
        }}
        if (done1 && done2) {{ break; }}
    }}
    let d1 = select(uv.y - uv1.y, uv.x - uv1.x, is_horz);
    let d2 = select(uv2.y - uv.y, uv2.x - uv.x, is_horz);
    let dist_min = min(d1, d2);
    let span = max(d1 + d2, 1e-5);
    let pixel_off = -dist_min / span + 0.5;
    let is_l_center_smaller = l_m < l_avg;
    let le_near = select(le2, le1, d1 < d2);
    let good_span = (le_near < 0.0) != is_l_center_smaller;
    var final_off = select(0.0, pixel_off, good_span);

    let l_sub = (2.0 * (l_n + l_s + l_w + l_e) + (l_nw + l_ne + l_sw + l_se)) / 12.0;
    let sub_1 = clamp(abs(l_sub - l_m) / max(l_range, 1e-5), 0.0, 1.0);
    let sub_2 = (-2.0 * sub_1 + 3.0) * sub_1 * sub_1;
    let sub_off = sub_2 * sub_2 * 0.75;
    final_off = max(final_off, sub_off);

    var out_uv = uv;
    if (is_horz) {{
        out_uv.y = out_uv.y + final_off * signed_step;
    }} else {{
        out_uv.x = out_uv.x + final_off * signed_step;
    }}
    return vec4<f32>(textureSampleLevel(t_ldr, s_linear, clamp(out_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, 1.0);
}}
"#
    )
}

pub struct PostFxTargets {
    width: u32,
    height: u32,
    bloom_w: u32,
    bloom_h: u32,
    pub generation: u64,
    pub hdr_color: wgpu::Texture,
    pub hdr_color_view: wgpu::TextureView,
    _g_normal_rough: wgpu::Texture,
    pub g_normal_rough_view: wgpu::TextureView,
    pub hdr_depth: wgpu::Texture,
    pub hdr_depth_view: wgpu::TextureView,
    _ssao_raw: wgpu::Texture,
    ssao_raw_view: wgpu::TextureView,
    _ssao_blur: wgpu::Texture,
    ssao_blur_view: wgpu::TextureView,
    _ssr_tex: wgpu::Texture,
    ssr_view: wgpu::TextureView,
    _bloom_a: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    _bloom_b: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    _bloom_tmp: wgpu::Texture,
    bloom_tmp_view: wgpu::TextureView,
    _post_hdr: wgpu::Texture,
    post_hdr_view: wgpu::TextureView,
    _dof_tex: wgpu::Texture,
    dof_view: wgpu::TextureView,
    _ssr_hdr_pyr: wgpu::Texture,
    ssr_pyr_mip_views: [wgpu::TextureView; 4],
    ssr_pyr_down_bgs: [wgpu::BindGroup; 3],
    ldr_pre_aa: HashMap<wgpu::TextureFormat, (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup)>,
    ssao_bg: wgpu::BindGroup,
    ssao_blur_bg: wgpu::BindGroup,
    ssr_bg: wgpu::BindGroup,
    prefilter_bg: wgpu::BindGroup,
    down_bg: wgpu::BindGroup,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    dof_bg: wgpu::BindGroup,
    ssao_initialized: bool,
    ssr_initialized: bool,
    bloom_initialized: bool,
}

impl PostFxTargets {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        single_bgl: &wgpu::BindGroupLayout,
        ssao_bgl: &wgpu::BindGroupLayout,
        ssao_blur_bgl: &wgpu::BindGroupLayout,
        ssr_bgl: &wgpu::BindGroupLayout,
        dof_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
        generation: u64,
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
        let copyable_hdr_usage =
            hdr_usage | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        let hdr_color = make_tex(
            "zulvox-hdr-color",
            width,
            height,
            HDR_COLOR_FORMAT,
            copyable_hdr_usage,
        );
        let g_normal_rough = make_tex(
            "zulvox-g-normal-rough",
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
            copyable_hdr_usage,
        );
        let ssao_raw = make_tex(
            "zulvox-ssao-raw",
            half_w,
            half_h,
            HDR_COLOR_FORMAT,
            hdr_usage,
        );
        let ssao_blur = make_tex(
            "zulvox-ssao-blur",
            half_w,
            half_h,
            HDR_COLOR_FORMAT,
            hdr_usage,
        );
        let ssr_tex = make_tex(
            "zulvox-ssr-tex",
            half_w,
            half_h,
            HDR_COLOR_FORMAT,
            hdr_usage,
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
        let post_hdr = make_tex(
            "zulvox-post-hdr",
            width,
            height,
            HDR_COLOR_FORMAT,
            hdr_usage,
        );
        let dof_tex = make_tex("zulvox-dof-tex", width, height, HDR_COLOR_FORMAT, hdr_usage);
        let ssr_hdr_pyr = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ssr-hdr-pyr"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 4,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_COLOR_FORMAT,
            usage: copyable_hdr_usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let ssr_pyr_full_view = ssr_hdr_pyr.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: 0,
            mip_level_count: Some(4),
            ..Default::default()
        });
        let ssr_pyr_mip_views: [wgpu::TextureView; 4] = std::array::from_fn(|mip| {
            ssr_hdr_pyr.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: mip as u32,
                mip_level_count: Some(1),
                ..Default::default()
            })
        });

        let hdr_color_view = hdr_color.create_view(&wgpu::TextureViewDescriptor::default());
        let g_normal_rough_view =
            g_normal_rough.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_depth_view = hdr_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let ssao_raw_view = ssao_raw.create_view(&wgpu::TextureViewDescriptor::default());
        let ssao_blur_view = ssao_blur.create_view(&wgpu::TextureViewDescriptor::default());
        let ssr_view = ssr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_a_view = bloom_a.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_b_view = bloom_b.create_view(&wgpu::TextureViewDescriptor::default());
        let bloom_tmp_view = bloom_tmp.create_view(&wgpu::TextureViewDescriptor::default());
        let post_hdr_view = post_hdr.create_view(&wgpu::TextureViewDescriptor::default());
        let dof_view = dof_tex.create_view(&wgpu::TextureViewDescriptor::default());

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

        let ssao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pfx-ssao-bg"),
            layout: ssao_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&g_normal_rough_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_depth_view),
                },
            ],
        });
        let ssao_blur_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pfx-ssao-blur-bg"),
            layout: ssao_blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&ssao_raw_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&g_normal_rough_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&hdr_depth_view),
                },
            ],
        });
        let ssr_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pfx-ssr-bg"),
            layout: ssr_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&ssr_pyr_full_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&g_normal_rough_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&hdr_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        let ssr_pyr_down_bgs: [wgpu::BindGroup; 3] = [
            make_single("zulvox-ssr-pyr-bg-0", &ssr_pyr_mip_views[0]),
            make_single("zulvox-ssr-pyr-bg-1", &ssr_pyr_mip_views[1]),
            make_single("zulvox-ssr-pyr-bg-2", &ssr_pyr_mip_views[2]),
        ];

        let prefilter_bg = make_single("zulvox-pfx-prefilter-bg", &hdr_color_view);
        let down_bg = make_single("zulvox-pfx-down-bg", &bloom_a_view);
        let blur_h_bg = make_single("zulvox-pfx-blur-h-bg", &bloom_b_view);
        let blur_v_bg = make_single("zulvox-pfx-blur-v-bg", &bloom_tmp_view);

        let make_color_depth_bg =
            |label: &str, layout: &wgpu::BindGroupLayout, color_view: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(color_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&hdr_depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                })
            };
        let dof_bg = make_color_depth_bg("zulvox-pfx-dof-bg", dof_bgl, &post_hdr_view);

        Self {
            width,
            height,
            bloom_w,
            bloom_h,
            generation,
            hdr_color,
            hdr_color_view,
            _g_normal_rough: g_normal_rough,
            g_normal_rough_view,
            hdr_depth,
            hdr_depth_view,
            _ssao_raw: ssao_raw,
            ssao_raw_view,
            _ssao_blur: ssao_blur,
            ssao_blur_view,
            _ssr_tex: ssr_tex,
            ssr_view,
            _bloom_a: bloom_a,
            bloom_a_view,
            _bloom_b: bloom_b,
            bloom_b_view,
            _bloom_tmp: bloom_tmp,
            bloom_tmp_view,
            _post_hdr: post_hdr,
            post_hdr_view,
            _dof_tex: dof_tex,
            dof_view,
            _ssr_hdr_pyr: ssr_hdr_pyr,
            ssr_pyr_mip_views,
            ssr_pyr_down_bgs,
            ldr_pre_aa: HashMap::new(),
            ssao_bg,
            ssao_blur_bg,
            ssr_bg,
            prefilter_bg,
            down_bg,
            blur_h_bg,
            blur_v_bg,
            dof_bg,
            ssao_initialized: false,
            ssr_initialized: false,
            bloom_initialized: false,
        }
    }
}

pub struct PostFxPass {
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    single_bgl: wgpu::BindGroupLayout,
    ssao_bgl: wgpu::BindGroupLayout,
    ssao_blur_bgl: wgpu::BindGroupLayout,
    ssr_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,
    dof_bgl: wgpu::BindGroupLayout,
    cinematic_bgl: wgpu::BindGroupLayout,
    comp_layout: wgpu::PipelineLayout,
    cinematic_layout: wgpu::PipelineLayout,
    comp_shader: wgpu::ShaderModule,
    cinematic_shader: wgpu::ShaderModule,
    fxaa_shader: wgpu::ShaderModule,
    single_layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    ssao_pipeline: wgpu::RenderPipeline,
    ssao_blur_pipeline: wgpu::RenderPipeline,
    ssr_downsample_pipeline: wgpu::RenderPipeline,
    ssr_pipeline: wgpu::RenderPipeline,
    prefilter_pipeline: wgpu::RenderPipeline,
    downsample_pipeline: wgpu::RenderPipeline,
    blur_h_pipeline: wgpu::RenderPipeline,
    blur_v_pipeline: wgpu::RenderPipeline,
    combine_hdr_pipeline: wgpu::RenderPipeline,
    dof_pipeline: wgpu::RenderPipeline,
    composite_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    cinematic_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    fxaa_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    targets: Option<PostFxTargets>,
    next_gen: u64,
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
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<PostFxUniforms>() as u64),
                },
                count: None,
            }],
        });
        let tex_float_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let tex_unfilter_float_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let tex_depth_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let single_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-single-bgl"),
            entries: &[tex_float_entry(0), sampler_entry(1)],
        });
        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-ssao-bgl"),
            entries: &[tex_unfilter_float_entry(0), tex_depth_entry(1)],
        });
        let ssao_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-ssao-blur-bgl"),
            entries: &[
                tex_unfilter_float_entry(0),
                tex_unfilter_float_entry(1),
                tex_depth_entry(2),
            ],
        });
        let ssr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-ssr-bgl"),
            entries: &[
                tex_float_entry(0),
                tex_unfilter_float_entry(1),
                tex_depth_entry(2),
                sampler_entry(3),
            ],
        });
        let tex_3d_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-comp-bgl"),
            entries: &[
                tex_float_entry(0),
                tex_float_entry(1),
                tex_float_entry(2),
                tex_float_entry(3),
                sampler_entry(4),
                tex_3d_entry(5),
            ],
        });
        let color_depth_bgl = |label: &str| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[tex_float_entry(0), tex_depth_entry(1), sampler_entry(2)],
            })
        };
        let dof_bgl = color_depth_bgl("zulvox-pfx-dof-bgl");
        let cinematic_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pfx-cinematic-bgl"),
            entries: &[
                tex_float_entry(0),
                tex_depth_entry(1),
                sampler_entry(2),
                tex_3d_entry(3),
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

        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-bloom-shader"),
            source: wgpu::ShaderSource::Wgsl(bloom_shader_wgsl().into()),
        });
        let ssao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-ssao-shader"),
            source: wgpu::ShaderSource::Wgsl(ssao_shader_wgsl().into()),
        });
        let ssao_blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-ssao-blur-shader"),
            source: wgpu::ShaderSource::Wgsl(ssao_blur_shader_wgsl().into()),
        });
        let ssr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-ssr-shader"),
            source: wgpu::ShaderSource::Wgsl(ssr_shader_wgsl().into()),
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-composite-shader"),
            source: wgpu::ShaderSource::Wgsl(composite_shader_wgsl().into()),
        });
        let dof_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-dof-shader"),
            source: wgpu::ShaderSource::Wgsl(dof_shader_wgsl().into()),
        });
        let cinematic_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-cinematic-shader"),
            source: wgpu::ShaderSource::Wgsl(cinematic_composite_shader_wgsl().into()),
        });
        let ssr_down_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-ssr-down-shader"),
            source: wgpu::ShaderSource::Wgsl(ssr_downsample_shader_wgsl().into()),
        });
        let fxaa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pfx-fxaa-shader"),
            source: wgpu::ShaderSource::Wgsl(fxaa_shader_wgsl().into()),
        });

        let make_layout = |label: &str, src_bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&uniform_bgl), Some(src_bgl)],
                immediate_size: 0,
            })
        };
        let single_layout = make_layout("zulvox-pfx-single-layout", &single_bgl);
        let ssao_layout = make_layout("zulvox-pfx-ssao-layout", &ssao_bgl);
        let ssao_blur_layout = make_layout("zulvox-pfx-ssao-blur-layout", &ssao_blur_bgl);
        let ssr_layout = make_layout("zulvox-pfx-ssr-layout", &ssr_bgl);
        let comp_layout = make_layout("zulvox-pfx-comp-layout", &comp_bgl);
        let dof_layout = make_layout("zulvox-pfx-dof-layout", &dof_bgl);
        let cinematic_layout = make_layout("zulvox-pfx-cinematic-layout", &cinematic_bgl);

        let make_pipe = |label: &str,
                         layout: &wgpu::PipelineLayout,
                         module: &wgpu::ShaderModule,
                         entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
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
                    module,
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

        let ssao_pipeline = make_pipe("zulvox-pfx-ssao", &ssao_layout, &ssao_shader, "fs_ssao");
        let ssao_blur_pipeline = make_pipe(
            "zulvox-pfx-ssao-blur",
            &ssao_blur_layout,
            &ssao_blur_shader,
            "fs_ssao_blur",
        );
        let ssr_downsample_pipeline = make_pipe(
            "zulvox-pfx-ssr-down",
            &single_layout,
            &ssr_down_shader,
            "fs_ssr_downsample",
        );
        let ssr_pipeline = make_pipe("zulvox-pfx-ssr", &ssr_layout, &ssr_shader, "fs_ssr");
        let prefilter_pipeline = make_pipe(
            "zulvox-pfx-prefilter",
            &single_layout,
            &bloom_shader,
            "fs_prefilter",
        );
        let downsample_pipeline = make_pipe(
            "zulvox-pfx-downsample",
            &single_layout,
            &bloom_shader,
            "fs_downsample",
        );
        let blur_h_pipeline = make_pipe(
            "zulvox-pfx-blur-h",
            &single_layout,
            &bloom_shader,
            "fs_blur_h",
        );
        let blur_v_pipeline = make_pipe(
            "zulvox-pfx-blur-v",
            &single_layout,
            &bloom_shader,
            "fs_blur_v",
        );
        let combine_hdr_pipeline = make_pipe(
            "zulvox-pfx-combine-hdr",
            &comp_layout,
            &comp_shader,
            "fs_combine_hdr",
        );
        let dof_pipeline = make_pipe("zulvox-pfx-dof", &dof_layout, &dof_shader, "fs_dof");

        Self {
            uniform_buf,
            uniform_bg,
            single_bgl,
            ssao_bgl,
            ssao_blur_bgl,
            ssr_bgl,
            comp_bgl,
            dof_bgl,
            cinematic_bgl,
            comp_layout,
            cinematic_layout,
            comp_shader,
            cinematic_shader,
            fxaa_shader,
            single_layout,
            sampler,
            ssao_pipeline,
            ssao_blur_pipeline,
            ssr_downsample_pipeline,
            ssr_pipeline,
            prefilter_pipeline,
            downsample_pipeline,
            blur_h_pipeline,
            blur_v_pipeline,
            combine_hdr_pipeline,
            dof_pipeline,
            composite_pipelines: HashMap::new(),
            cinematic_pipelines: HashMap::new(),
            fxaa_pipelines: HashMap::new(),
            targets: None,
            next_gen: 1,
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
            let gen_id = self.next_gen;
            self.next_gen += 1;
            self.targets = Some(PostFxTargets::new(
                device,
                &self.single_bgl,
                &self.ssao_bgl,
                &self.ssao_blur_bgl,
                &self.ssr_bgl,
                &self.dof_bgl,
                &self.sampler,
                w,
                h,
                gen_id,
            ));
        }
    }

    pub fn targets(&self) -> &PostFxTargets {
        self.targets
            .as_ref()
            .expect("ensure_targets must be called before targets")
    }

    fn ensure_composite_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if !self.composite_pipelines.contains_key(&format) {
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
        if !self.cinematic_pipelines.contains_key(&format) {
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("zulvox-pfx-cinematic-composite"),
                layout: Some(&self.cinematic_layout),
                vertex: wgpu::VertexState {
                    module: &self.cinematic_shader,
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
                    module: &self.cinematic_shader,
                    entry_point: Some("fs_cinematic_composite"),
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
            self.cinematic_pipelines.insert(format, pipe);
        }
        if !self.fxaa_pipelines.contains_key(&format) {
            let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("zulvox-pfx-fxaa"),
                layout: Some(&self.single_layout),
                vertex: wgpu::VertexState {
                    module: &self.fxaa_shader,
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
                    module: &self.fxaa_shader,
                    entry_point: Some("fs_fxaa"),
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
            self.fxaa_pipelines.insert(format, pipe);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        config: &PostFxConfig,
        view_proj: Mat4,
        prev_view_proj: Mat4,
        camera_pos: [f32; 3],
        fxaa_enabled: bool,
        grade: &crate::lut3d::ResolvedPostFxGrade,
        lut_view: &wgpu::TextureView,
        lut_size: u32,
    ) {
        self.ensure_composite_pipeline(device, target_format);
        let targets = self
            .targets
            .as_mut()
            .expect("ensure_targets must be called before encode");

        let mut bloom = config.bloom.clone().unwrap_or_default();
        if let Some(bi) = grade.bloom_intensity {
            bloom.intensity = bi;
            bloom.enabled = bi > 0.0;
        }
        let bloom_enabled = bloom.enabled && bloom.intensity > 0.0;
        let ssao = config.ssao.clone().unwrap_or_default();
        let ssao_enabled = ssao.enabled && ssao.intensity > 0.0;
        let ssr = config.ssr.clone().unwrap_or_default();
        let ssr_enabled = ssr.enabled && ssr.intensity > 0.0;
        let dof_enabled = config
            .dof
            .as_ref()
            .is_some_and(|d| d.enabled && d.max_blur > 0.0);
        let dof = config.dof.clone().unwrap_or_default();
        let mb_enabled = config
            .motion_blur
            .as_ref()
            .is_some_and(|m| m.enabled && m.intensity > 0.0);
        let mb = config.motion_blur.clone().unwrap_or_default();

        let uniforms = PostFxUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
            bloom_params: [
                bloom.threshold.max(0.0),
                bloom.knee.max(0.0001),
                bloom.intensity.max(0.0),
                bloom.radius.max(0.25),
            ],
            grade_params: [
                grade.exposure.unwrap_or(config.exposure).max(0.0),
                grade.vignette.unwrap_or(config.vignette).clamp(0.0, 1.0),
                grade.contrast.unwrap_or(config.contrast).max(0.0),
                grade.saturation.unwrap_or(config.saturation).max(0.0),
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
                if ssao_enabled { 1.0 } else { 0.0 },
                if ssr_enabled { 1.0 } else { 0.0 },
            ],
            ssao_params: [
                ssao.radius.max(0.05),
                ssao.bias.max(0.002),
                ssao.intensity.max(0.0),
                ssao.samples.clamp(8, 32) as f32,
            ],
            ssr_params: [
                ssr.max_steps.clamp(4, 64) as f32,
                ssr.max_distance.max(0.5),
                ssr.thickness.max(0.02),
                ssr.max_roughness.clamp(0.01, 1.0),
            ],
            ssr_extra: [
                ssr.intensity.max(0.0),
                targets.width as f32,
                targets.height as f32,
                0.0,
            ],
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            dof_params: [
                dof.focus_distance.max(0.1),
                dof.focus_range.max(0.05),
                dof.max_blur.clamp(0.0, 24.0),
                dof.bokeh_samples.clamp(8, 32) as f32,
            ],
            mb_params: [
                mb.intensity.max(0.0),
                mb.samples.clamp(4, 16) as f32,
                mb.max_velocity.clamp(0.0, 0.25),
                if mb_enabled { 1.0 } else { 0.0 },
            ],
            lut_color_params: [
                grade.temperature,
                grade.tint,
                if grade.lut_asset.is_some() {
                    grade.lut_intensity
                } else {
                    0.0
                },
                lut_size.max(2) as f32,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if ssao_enabled {
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-ssao-pass",
                &targets.ssao_raw_view,
                &self.ssao_pipeline,
                &self.uniform_bg,
                &targets.ssao_bg,
            );
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-ssao-blur-pass",
                &targets.ssao_blur_view,
                &self.ssao_blur_pipeline,
                &self.uniform_bg,
                &targets.ssao_blur_bg,
            );
            targets.ssao_initialized = true;
        } else if !targets.ssao_initialized {
            clear_target(
                encoder,
                "zulvox-pfx-ssao-clear",
                &targets.ssao_blur_view,
                wgpu::Color::WHITE,
            );
            targets.ssao_initialized = true;
        }

        if ssr_enabled {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &targets.hdr_color,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &targets._ssr_hdr_pyr,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: targets.width,
                    height: targets.height,
                    depth_or_array_layers: 1,
                },
            );
            for mip in 0..3usize {
                run_fullscreen_pass(
                    encoder,
                    "zulvox-pfx-ssr-pyr-down",
                    &targets.ssr_pyr_mip_views[mip + 1],
                    &self.ssr_downsample_pipeline,
                    &self.uniform_bg,
                    &targets.ssr_pyr_down_bgs[mip],
                );
            }
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-ssr-pass",
                &targets.ssr_view,
                &self.ssr_pipeline,
                &self.uniform_bg,
                &targets.ssr_bg,
            );
            targets.ssr_initialized = true;
        } else if !targets.ssr_initialized {
            clear_target(
                encoder,
                "zulvox-pfx-ssr-clear",
                &targets.ssr_view,
                wgpu::Color::TRANSPARENT,
            );
            targets.ssr_initialized = true;
        }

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
            clear_target(
                encoder,
                "zulvox-pfx-bloom-clear",
                &targets.bloom_b_view,
                wgpu::Color::BLACK,
            );
            targets.bloom_initialized = true;
        }

        let use_fxaa = fxaa_enabled && target_format != HDR_COLOR_FORMAT;
        if use_fxaa && !targets.ldr_pre_aa.contains_key(&target_format) {
            let pre_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-pfx-ldr-pre-aa"),
                size: wgpu::Extent3d {
                    width: targets.width,
                    height: targets.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let pre_view = pre_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let pre_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-pfx-fxaa-bg"),
                layout: &self.single_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&pre_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            targets
                .ldr_pre_aa
                .insert(target_format, (pre_tex, pre_view, pre_bg));
        }
        let comp_target = if use_fxaa {
            &targets.ldr_pre_aa[&target_format].1
        } else {
            target_view
        };

        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pfx-composite-bg"),
            layout: &self.comp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&targets.hdr_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&targets.bloom_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&targets.ssao_blur_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&targets.ssr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(lut_view),
                },
            ],
        });

        if dof_enabled || mb_enabled {
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-combine-hdr-pass",
                &targets.post_hdr_view,
                &self.combine_hdr_pipeline,
                &self.uniform_bg,
                &composite_bg,
            );
            let cin_color_view = if dof_enabled {
                run_fullscreen_pass(
                    encoder,
                    "zulvox-pfx-dof-pass",
                    &targets.dof_view,
                    &self.dof_pipeline,
                    &self.uniform_bg,
                    &targets.dof_bg,
                );
                &targets.dof_view
            } else {
                &targets.post_hdr_view
            };
            let cin_src_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-pfx-cin-bg"),
                layout: &self.cinematic_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(cin_color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&targets.hdr_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(lut_view),
                    },
                ],
            });
            let cin_pipe = &self.cinematic_pipelines[&target_format];
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-cinematic-composite-pass",
                comp_target,
                cin_pipe,
                &self.uniform_bg,
                &cin_src_bg,
            );
        } else {
            let comp_pipe = &self.composite_pipelines[&target_format];
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-composite-pass",
                comp_target,
                comp_pipe,
                &self.uniform_bg,
                &composite_bg,
            );
        }
        if use_fxaa {
            let fxaa_pipe = &self.fxaa_pipelines[&target_format];
            let pre_bg = &targets.ldr_pre_aa[&target_format].2;
            run_fullscreen_pass(
                encoder,
                "zulvox-pfx-fxaa-pass",
                target_view,
                fxaa_pipe,
                &self.uniform_bg,
                pre_bg,
            );
        }
    }
}

fn clear_target(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    color: wgpu::Color,
) {
    let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(color),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postfx_ssr_uses_uv_mapping_for_half_res_target_and_validates() {
        let ssr_wgsl = ssr_shader_wgsl();
        assert!(ssr_wgsl.contains("in.uv * vec2<f32>(full_dim)"));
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
                label: Some("zulvox-postfx-test-dev"),
                ..Default::default()
            }))
        else {
            return;
        };
        for (name, src) in [
            ("bloom", bloom_shader_wgsl()),
            ("ssao", ssao_shader_wgsl()),
            ("ssao_blur", ssao_blur_shader_wgsl()),
            ("ssr", ssr_wgsl),
            ("composite", composite_shader_wgsl()),
            ("dof", dof_shader_wgsl()),
            ("cinematic", cinematic_composite_shader_wgsl()),
            ("ssr_down", ssr_downsample_shader_wgsl()),
            ("fxaa", fxaa_shader_wgsl()),
        ] {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            if let Some(err) = pollster::block_on(scope.pop()) {
                panic!("postfx {name} WGSL validation failed: {err}");
            }
        }
    }
}
