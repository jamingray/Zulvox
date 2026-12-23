use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::postfx::{HDR_COLOR_FORMAT, HDR_DEPTH_FORMAT};
use crate::renderer::GpuLight;

pub const MAX_DEFERRED_LIGHTS: usize = 64;
pub const G_ALBEDO_METAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
pub const G_NORMAL_ROUGH_FORMAT: wgpu::TextureFormat = HDR_COLOR_FORMAT;
pub const G_EMISSIVE_AO_FORMAT: wgpu::TextureFormat = HDR_COLOR_FORMAT;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DeferredLightUniforms {
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub camera_fwd: [f32; 4],
    pub ambient: [f32; 4],
    pub fog_color_density: [f32; 4],
    /// `x = light_count`, `y = dir_shadow_idx`, `z = width`, `w = height`.
    pub light_params: [u32; 4],
    /// `x = gi_intensity`, `y = gi_enabled (0/1)`, `z = 0`, `w = 0`.
    pub gi_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DeferredLightUniforms>() == 160);

const GBUFFER_SHADER_WGSL: &str = r#"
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
    emissive_factor: vec4<f32>,
    map_flags: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(1) @binding(0)
var<storage, read> draws: array<DrawUniform>;

@group(2) @binding(0)
var t_albedo: texture_2d<f32>;
@group(2) @binding(1)
var s_albedo: sampler;
@group(2) @binding(2)
var t_normal: texture_2d<f32>;
@group(2) @binding(3)
var t_mr: texture_2d<f32>;
@group(2) @binding(4)
var t_emissive: texture_2d<f32>;
@group(2) @binding(5)
var t_ao: texture_2d<f32>;
@group(2) @binding(6)
var s_pbr: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) vert_color: vec4<f32>,
    @location(4) @interpolate(flat) draw_idx: u32,
}

struct GBufferOut {
    @location(0) albedo_metal: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
    @location(2) emissive_ao: vec4<f32>,
}

@vertex
fn vs_gbuffer(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> VertexOut {
    let d = draws[instance_idx];
    let wp = d.model * vec4<f32>(in.pos, 1.0);
    let wn = normalize((d.normal_mat * vec4<f32>(in.normal, 0.0)).xyz);
    var out: VertexOut;
    out.clip_pos = frame.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = wn;
    out.uv = in.uv;
    out.vert_color = in.color;
    out.draw_idx = instance_idx;
    return out;
}

fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    return p;
}

fn perturb_normal(
    world_pos: vec3<f32>,
    base_normal: vec3<f32>,
    uv: vec2<f32>,
    normal_tex: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {
    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2perp = cross(dp2, base_normal);
    let dp1perp = cross(base_normal, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let invmax_sq = max(dot(t, t), dot(b, b));
    let safe = invmax_sq > 1e-12;
    let invmax = select(0.0, inverseSqrt(max(invmax_sq, 1e-12)), safe);
    var map_n = normal_tex * 2.0 - vec3<f32>(1.0);
    map_n = vec3<f32>(map_n.x * normal_scale, map_n.y * normal_scale, map_n.z);
    let candidate = t * (invmax * map_n.x) + b * (invmax * map_n.y) + base_normal * map_n.z;
    let clen_sq = dot(candidate, candidate);
    let valid = safe && (clen_sq > 1e-12);
    let perturbed = candidate * inverseSqrt(max(clen_sq, 1e-12));
    return select(base_normal, perturbed, valid);
}

@fragment
fn fs_gbuffer(in: VertexOut) -> GBufferOut {
    let d = draws[in.draw_idx];
    let tex_sample = textureSample(t_albedo, s_albedo, in.uv);
    let normal_sample = textureSample(t_normal, s_pbr, in.uv);
    let mr_sample = textureSample(t_mr, s_pbr, in.uv);
    let em_sample = textureSample(t_emissive, s_pbr, in.uv);
    let ao_sample = textureSample(t_ao, s_pbr, in.uv);

    let use_tex = d.pbr_flags.w;
    let use_normal = d.map_flags.x;
    let use_mr = d.map_flags.y;
    let use_em = d.map_flags.z;
    let use_ao = d.map_flags.w;

    let albedo_rgba = mix(vec4<f32>(1.0), tex_sample, use_tex) * d.base_color * in.vert_color;
    let alpha_cutoff = f32(d.entity_id_pad.z & 0xffffu) / 65535.0;
    let mat_flags = d.entity_id_pad.z >> 16u;
    if ((mat_flags & 3u) == 1u && albedo_rgba.a < alpha_cutoff) {
        discard;
    }
    let geom_normal = normalize(in.world_normal);
    let mapped_normal = perturb_normal(
        in.world_pos,
        geom_normal,
        in.uv,
        normal_sample.rgb,
        d.emissive_factor.w,
    );
    let n = select(geom_normal, mapped_normal, use_normal > 0.5);

    let metallic = clamp(mix(clamp(d.pbr_flags.x, 0.0, 1.0), mr_sample.b, use_mr), 0.0, 1.0);
    let roughness = clamp(mix(clamp(d.pbr_flags.y, 0.05, 1.0), mr_sample.g, use_mr), 0.05, 1.0);
    let ao = clamp(mix(1.0, ao_sample.r, use_ao), 0.0, 1.0);
    let em_tex = mix(vec3<f32>(1.0), em_sample.rgb, use_em);
    let receive_shadow = d.entity_id_pad.y != 0u;

    var out: GBufferOut;
    out.albedo_metal = vec4<f32>(clamp(albedo_rgba.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), metallic);
    out.normal_rough = vec4<f32>(oct_encode(n), roughness, metallic);
    out.emissive_ao = vec4<f32>(max(d.emissive_factor.rgb * em_tex, vec3<f32>(0.0)), ao + select(0.0, 2.0, receive_shadow));
    return out;
}
"#;

const DEFERRED_LIGHT_SHADER_WGSL: &str = r#"
struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_pad: vec4<f32>,
}

struct DeferredLightUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_fwd: vec4<f32>,
    ambient: vec4<f32>,
    fog_color_density: vec4<f32>,
    light_params: vec4<u32>,
    gi_params: vec4<f32>,
}

struct ShadowUniforms {
    csm_view_proj: array<mat4x4<f32>, 3>,
    csm_splits: vec4<f32>,
    spot_view_proj: array<mat4x4<f32>, 2>,
    spot_meta: array<vec4<f32>, 2>,
    point_view_proj: array<mat4x4<f32>, 6>,
    point_meta: vec4<f32>,
    point_pos_range: vec4<f32>,
    dir_meta: vec4<f32>,
    dir_extra: vec4<f32>,
    ibl_params: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u: DeferredLightUniforms;

@group(1) @binding(0)
var<storage, read> lights: array<GpuLight>;

@group(2) @binding(0)
var t_albedo_metal: texture_2d<f32>;
@group(2) @binding(1)
var t_normal_rough: texture_2d<f32>;
@group(2) @binding(2)
var t_emissive_ao: texture_2d<f32>;
@group(2) @binding(3)
var t_depth: texture_depth_2d;
@group(2) @binding(4)
var t_gi_blur: texture_2d<f32>;
@group(2) @binding(5)
var s_linear: sampler;

@group(3) @binding(0)
var t_shadow_array: texture_depth_2d_array;
@group(3) @binding(1)
var s_shadow: sampler_comparison;
@group(3) @binding(2)
var<uniform> shadow_u: ShadowUniforms;
@group(3) @binding(3)
var t_ibl_irradiance: texture_cube<f32>;
@group(3) @binding(4)
var t_ibl_prefilter: texture_cube<f32>;
@group(3) @binding(5)
var t_brdf_lut: texture_2d<f32>;
@group(3) @binding(6)
var s_ibl: sampler;

struct GpuReflectionProbe {
    center_shape: vec4<f32>,
    extents_blend: vec4<f32>,
    tint_intensity: vec4<f32>,
    rot_boxproj: vec4<f32>,
    inv_model: mat4x4<f32>,
}

struct ProbeUniforms {
    count_pad: vec4<u32>,
    probes: array<GpuReflectionProbe, 4>,
}

@group(3) @binding(7)
var<uniform> probe_u: ProbeUniforms;
@group(3) @binding(8)
var t_probe_irradiance: texture_cube_array<f32>;
@group(3) @binding(9)
var t_probe_prefilter: texture_cube_array<f32>;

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

const PI: f32 = 3.14159265359;

fn dist_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.0001);
}

fn geom_schlick(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 0.0001);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_gloss = vec3<f32>(1.0 - roughness);
    return f0 + (max(max_gloss, f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn rotate_ibl_dir(d: vec3<f32>) -> vec3<f32> {
    let c = shadow_u.ibl_params.z;
    let s = shadow_u.ibl_params.w;
    return vec3<f32>(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

fn rotate_probe_dir(d: vec3<f32>, c: f32, s: f32) -> vec3<f32> {
    return vec3<f32>(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

fn sample_localized_probes(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    roughness: f32,
    f_ibl: vec3<f32>,
    kd_ibl: vec3<f32>,
    albedo: vec3<f32>,
    ao: f32,
    brdf: vec2<f32>,
    base_ibl: vec3<f32>,
) -> vec3<f32> {
    let count = min(probe_u.count_pad.x, 4u);
    if (count == 0u) {
        return base_ibl;
    }
    let refl = reflect(-v, n);
    var acc = vec3<f32>(0.0);
    var total_w = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let p = probe_u.probes[i];
        let local_p = (p.inv_model * vec4<f32>(world_pos, 1.0)).xyz;
        let ext = max(p.extents_blend.xyz, vec3<f32>(0.001));
        let blend_d = max(p.extents_blend.w, 0.001);
        var w = 0.0;
        if (p.center_shape.w < 0.5) {
            let dist_out = max(abs(local_p) - ext, vec3<f32>(0.0));
            let d = length(dist_out);
            let inside_d = min(ext.x - abs(local_p.x), min(ext.y - abs(local_p.y), ext.z - abs(local_p.z)));
            if (d <= 0.0001) {
                w = clamp(inside_d / blend_d, 0.0, 1.0);
            }
        } else {
            let rad = ext.x;
            let dist = length(local_p);
            if (dist < rad) {
                w = clamp((rad - dist) / blend_d, 0.0, 1.0);
            }
        }
        if (w <= 0.001) {
            continue;
        }
        var sample_refl = refl;
        if (p.center_shape.w < 0.5 && p.rot_boxproj.z > 0.5) {
            let local_r = (p.inv_model * vec4<f32>(refl, 0.0)).xyz;
            let inv_r = vec3<f32>(
                select(1e6, 1.0 / local_r.x, abs(local_r.x) > 1e-5),
                select(1e6, 1.0 / local_r.y, abs(local_r.y) > 1e-5),
                select(1e6, 1.0 / local_r.z, abs(local_r.z) > 1e-5),
            );
            let t1 = (ext - local_p) * inv_r;
            let t2 = (-ext - local_p) * inv_r;
            let tmax = max(t1, t2);
            let t = min(tmax.x, min(tmax.y, tmax.z));
            if (t > 0.0) {
                sample_refl = normalize(local_p + local_r * t);
            }
        }
        let irr_dir = rotate_probe_dir(n, p.rot_boxproj.x, p.rot_boxproj.y);
        let ref_dir = rotate_probe_dir(sample_refl, p.rot_boxproj.x, p.rot_boxproj.y);
        let p_irr = textureSampleLevel(t_probe_irradiance, s_ibl, irr_dir, i32(i), 0.0).rgb * p.tint_intensity.rgb;
        let p_pref = textureSampleLevel(
            t_probe_prefilter,
            s_ibl,
            ref_dir,
            i32(i),
            roughness * shadow_u.ibl_params.y,
        ).rgb * p.tint_intensity.rgb;
        let probe_col = (kd_ibl * p_irr * albedo + p_pref * (f_ibl * brdf.x + vec3<f32>(brdf.y)))
            * p.tint_intensity.w
            * ao;
        acc = acc + probe_col * w;
        total_w = total_w + w;
    }
    if (total_w <= 0.001) {
        return base_ibl;
    }
    let blend = clamp(total_w, 0.0, 1.0);
    return mix(base_ibl, acc / total_w, blend);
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

fn sample_shadow_layer_pcf(
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    l_dir: vec3<f32>,
    light_vp: mat4x4<f32>,
    layer: i32,
    bias: f32,
    normal_bias: f32,
    step: f32,
) -> f32 {
    let ndotl = max(dot(world_normal, l_dir), 0.0);
    let biased_pos = world_pos + world_normal * (normal_bias * (1.0 - 0.5 * ndotl));
    let light_clip = light_vp * vec4<f32>(biased_pos, 1.0);
    let inv_w = select(1.0, 1.0 / light_clip.w, abs(light_clip.w) > 1e-6);
    let ndc = light_clip.xyz * inv_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth_bias = bias + bias * 1.5 * (1.0 - ndotl);
    let safe_z = clamp(ndc.z - depth_bias, 0.0, 1.0);
    let in_bounds = light_clip.w > 0.0
        && uv.x >= 0.0 && uv.x <= 1.0
        && uv.y >= 0.0 && uv.y <= 1.0
        && ndc.z >= 0.0 && ndc.z <= 1.0;

    if (!in_bounds) {
        return 1.0;
    }

    var sum = 0.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let tap_uv = clamp(uv + vec2<f32>(f32(ox), f32(oy)) * step, vec2<f32>(0.0), vec2<f32>(1.0));
            sum = sum + textureSampleCompareLevel(t_shadow_array, s_shadow, tap_uv, layer, safe_z);
        }
    }
    return sum / 9.0;
}

fn sample_csm_shadow(world_pos: vec3<f32>, world_normal: vec3<f32>, l_dir: vec3<f32>) -> f32 {
    if (shadow_u.dir_meta.x <= 0.5) {
        return 1.0;
    }
    let cascade_count = clamp(i32(round(shadow_u.dir_meta.x)), 1, 3);
    let fwd_len = length(u.camera_fwd.xyz);
    let cam_fwd = select(vec3<f32>(0.0, 0.0, -1.0), u.camera_fwd.xyz / max(fwd_len, 1e-6), fwd_len > 1e-5);
    let view_dist = dot(world_pos - u.camera_pos.xyz, cam_fwd);
    if (view_dist > shadow_u.csm_splits.w) {
        return 1.0;
    }
    var layer = 0;
    var scale = 1.0;
    if (cascade_count > 1 && view_dist > shadow_u.csm_splits.x) {
        layer = 1;
        scale = 1.5;
    }
    if (cascade_count > 2 && view_dist > shadow_u.csm_splits.y) {
        layer = 2;
        scale = 2.2;
    }
    var vp = shadow_u.csm_view_proj[0];
    if (layer == 1) {
        vp = shadow_u.csm_view_proj[1];
    } else if (layer == 2) {
        vp = shadow_u.csm_view_proj[2];
    }
    let step = shadow_u.dir_extra.y * shadow_u.dir_extra.z;
    return sample_shadow_layer_pcf(
        world_pos,
        world_normal,
        l_dir,
        vp,
        layer,
        shadow_u.dir_meta.z * scale,
        shadow_u.dir_meta.w * scale,
        step,
    );
}

fn sample_spot_shadow(slot: i32, world_pos: vec3<f32>, world_normal: vec3<f32>, l_dir: vec3<f32>) -> f32 {
    var vp = shadow_u.spot_view_proj[0];
    var bias = shadow_u.spot_meta[0].z;
    if (slot == 1) {
        vp = shadow_u.spot_view_proj[1];
        bias = shadow_u.spot_meta[1].z;
    }
    let step = shadow_u.dir_extra.y * shadow_u.dir_extra.z;
    return sample_shadow_layer_pcf(
        world_pos,
        world_normal,
        l_dir,
        vp,
        3 + slot,
        bias,
        shadow_u.dir_meta.w * 0.75,
        step,
    );
}

fn sample_point_shadow(world_pos: vec3<f32>, world_normal: vec3<f32>, l_dir: vec3<f32>) -> f32 {
    let v = world_pos - shadow_u.point_pos_range.xyz;
    let av = abs(v);
    var face = 0;
    var vp = shadow_u.point_view_proj[0];
    if (av.x >= av.y && av.x >= av.z) {
        if (v.x >= 0.0) {
            face = 0;
            vp = shadow_u.point_view_proj[0];
        } else {
            face = 1;
            vp = shadow_u.point_view_proj[1];
        }
    } else if (av.y >= av.z) {
        if (v.y >= 0.0) {
            face = 2;
            vp = shadow_u.point_view_proj[2];
        } else {
            face = 3;
            vp = shadow_u.point_view_proj[3];
        }
    } else {
        if (v.z >= 0.0) {
            face = 4;
            vp = shadow_u.point_view_proj[4];
        } else {
            face = 5;
            vp = shadow_u.point_view_proj[5];
        }
    }
    let step = shadow_u.dir_extra.y * shadow_u.dir_extra.z;
    return sample_shadow_layer_pcf(
        world_pos,
        world_normal,
        l_dir,
        vp,
        5 + face,
        shadow_u.point_meta.z,
        shadow_u.dir_meta.w * 0.75,
        step,
    );
}

@fragment
fn fs_deferred_light(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dim = vec2<i32>(max(i32(u.light_params.z), 1), max(i32(u.light_params.w), 1));
    let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
    let nr = textureLoad(t_normal_rough, coord, 0);
    if (nr.b < 0.0) {
        discard;
    }

    let depth = textureLoad(t_depth, coord, 0);
    let sample_uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(dim);
    let world_pos = reconstruct_world_pos(sample_uv, depth, u.inv_view_proj);
    let am = textureLoad(t_albedo_metal, coord, 0);
    let em_ao = textureLoad(t_emissive_ao, coord, 0);

    let albedo = max(am.rgb, vec3<f32>(0.0));
    let metallic = clamp(am.a, 0.0, 1.0);
    let roughness = clamp(nr.b, 0.05, 1.0);
    let n = oct_decode(nr.xy);
    let receive_shadow = em_ao.a >= 1.5;
    let ao = clamp(select(em_ao.a, em_ao.a - 2.0, receive_shadow), 0.0, 1.0);

    let v = normalize(u.camera_pos.xyz - world_pos);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let count = min(u.light_params.x, 64u);
    let dir_shadow_idx = u.light_params.y;
    let dir_strength = clamp(shadow_u.dir_extra.x, 0.0, 1.0);

    var lo = vec3<f32>(0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let light = lights[i];
        let kind = light.pos_kind.w;
        var l_dir = normalize(-light.dir_range.xyz);
        var atten = 1.0;

        if (kind > 0.5) {
            let to_light = light.pos_kind.xyz - world_pos;
            let dist = max(length(to_light), 0.001);
            l_dir = to_light / dist;
            let range = max(light.dir_range.w, 1.0);
            let falloff = clamp(1.0 - dist / range, 0.0, 1.0);
            atten = (falloff * falloff) / (1.0 + 0.09 * dist + 0.032 * dist * dist);
            if (kind > 1.5) {
                let spot_cos = dot(-l_dir, normalize(light.dir_range.xyz));
                let outer = light.spot_pad.x;
                let inner = min(outer + 0.15, 0.999);
                atten = atten * clamp((spot_cos - outer) / max(inner - outer, 0.001), 0.0, 1.0);
            }
        }

        let radiance = light.color_intensity.rgb * light.color_intensity.a * atten;
        let h = normalize(v + l_dir);
        let n_dot_l = max(dot(n, l_dir), 0.0);
        let n_dot_v = max(dot(n, v), 0.0);
        let n_dot_h = max(dot(n, h), 0.0);

        let ndf = dist_ggx(n_dot_h, roughness);
        let g = geom_schlick(n_dot_v, roughness) * geom_schlick(n_dot_l, roughness);
        let f = fresnel_schlick(max(dot(h, v), 0.0), f0);

        let spec = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 0.001);
        let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);

        var light_shadow = 1.0;
        if (receive_shadow) {
            if (kind < 0.5 && shadow_u.dir_meta.x > 0.5 && i == dir_shadow_idx) {
                let csm = sample_csm_shadow(world_pos, n, l_dir);
                light_shadow = mix(1.0 - dir_strength, 1.0, csm);
            } else if (kind > 1.5) {
                if (shadow_u.spot_meta[0].x > 0.5 && u32(round(shadow_u.spot_meta[0].y)) == i) {
                    let s = sample_spot_shadow(0, world_pos, n, l_dir);
                    light_shadow = mix(1.0 - clamp(shadow_u.spot_meta[0].w, 0.0, 1.0), 1.0, s);
                } else if (shadow_u.spot_meta[1].x > 0.5 && u32(round(shadow_u.spot_meta[1].y)) == i) {
                    let s = sample_spot_shadow(1, world_pos, n, l_dir);
                    light_shadow = mix(1.0 - clamp(shadow_u.spot_meta[1].w, 0.0, 1.0), 1.0, s);
                }
            } else if (kind > 0.5 && shadow_u.point_meta.x > 0.5 && u32(round(shadow_u.point_meta.y)) == i) {
                let p = sample_point_shadow(world_pos, n, l_dir);
                light_shadow = mix(1.0 - clamp(shadow_u.point_meta.w, 0.0, 1.0), 1.0, p);
            }
        }

        lo = lo + (kd * albedo / PI + spec) * radiance * n_dot_l * light_shadow;
    }

    let hemi = n.y * 0.5 + 0.5;
    let ambient_col = u.ambient.rgb * u.ambient.a * mix(0.45, 1.15, hemi);
    var ambient_term = ambient_col * albedo * ao;
    if (shadow_u.ibl_params.x > 0.0001) {
        let n_dot_v = max(dot(n, v), 0.0);
        let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, roughness);
        let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
        let irradiance = textureSampleLevel(t_ibl_irradiance, s_ibl, rotate_ibl_dir(n), 0.0).rgb;
        let prefiltered = textureSampleLevel(
            t_ibl_prefilter,
            s_ibl,
            rotate_ibl_dir(reflect(-v, n)),
            roughness * shadow_u.ibl_params.y,
        ).rgb;
        let brdf = textureSampleLevel(t_brdf_lut, s_ibl, vec2<f32>(n_dot_v, roughness), 0.0).rg;
        let ibl_ambient = (kd_ibl * irradiance * albedo
            + prefiltered * (f_ibl * brdf.x + vec3<f32>(brdf.y)))
            * shadow_u.ibl_params.x
            * ao;
        let probed_ibl = sample_localized_probes(
            world_pos,
            n,
            v,
            roughness,
            f_ibl,
            kd_ibl,
            albedo,
            ao,
            brdf,
            ibl_ambient,
        );
        ambient_term = ambient_term * 0.25 + probed_ibl;
    } else if (probe_u.count_pad.x > 0u) {
        let n_dot_v = max(dot(n, v), 0.0);
        let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, roughness);
        let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
        let brdf = textureSampleLevel(t_brdf_lut, s_ibl, vec2<f32>(n_dot_v, roughness), 0.0).rg;
        ambient_term = sample_localized_probes(
            world_pos,
            n,
            v,
            roughness,
            f_ibl,
            kd_ibl,
            albedo,
            ao,
            brdf,
            ambient_term,
        );
    }

    var color = ambient_term + lo + max(em_ao.rgb, vec3<f32>(0.0));
    if (u.gi_params.y > 0.5) {
        let gi = max(textureSampleLevel(t_gi_blur, s_linear, sample_uv, 0.0).rgb, vec3<f32>(0.0));
        color = color + gi * albedo * (1.0 - metallic) * ao * max(u.gi_params.x, 0.0);
    }

    let fog_density = u.fog_color_density.w;
    if (fog_density > 0.0) {
        let dist = length(u.camera_pos.xyz - world_pos);
        let fog_factor = 1.0 - exp(-fog_density * dist);
        color = mix(color, u.fog_color_density.rgb, clamp(fog_factor, 0.0, 1.0));
    }

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
"#;

pub struct GBufferTargets {
    pub width: u32,
    pub height: u32,
    pub generation: u64,
    _albedo_metal: wgpu::Texture,
    pub albedo_metal_view: wgpu::TextureView,
    _emissive_ao: wgpu::Texture,
    pub emissive_ao_view: wgpu::TextureView,
}

impl GBufferTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32, generation: u64) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let make_tex = |label: &str, format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let albedo_metal = make_tex("zulvox-g-albedo-metal", G_ALBEDO_METAL_FORMAT);
        let emissive_ao = make_tex("zulvox-g-emissive-ao", G_EMISSIVE_AO_FORMAT);
        let albedo_metal_view = albedo_metal.create_view(&wgpu::TextureViewDescriptor::default());
        let emissive_ao_view = emissive_ao.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            width,
            height,
            generation,
            _albedo_metal: albedo_metal,
            albedo_metal_view,
            _emissive_ao: emissive_ao,
            emissive_ao_view,
        }
    }
}

pub struct DeferredPass {
    pub gbuffer_pipeline: wgpu::RenderPipeline,
    light_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    lights_buf: wgpu::Buffer,
    lights_bg: wgpu::BindGroup,
    gbuffer_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    targets: Option<GBufferTargets>,
    next_gen: u64,
    cached_gbuf_bg: Option<((u64, u64, u64), wgpu::BindGroup)>,
}

impl DeferredPass {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        frame_bgl: &wgpu::BindGroupLayout,
        draws_bgl: &wgpu::BindGroupLayout,
        tex_bgl: &wgpu::BindGroupLayout,
        shadow_bgl: &wgpu::BindGroupLayout,
        vertex_layout: wgpu::VertexBufferLayout<'static>,
    ) -> Self {
        let gbuffer_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-gbuffer-shader"),
            source: wgpu::ShaderSource::Wgsl(GBUFFER_SHADER_WGSL.into()),
        });
        let gbuffer_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-gbuffer-layout"),
            bind_group_layouts: &[Some(frame_bgl), Some(draws_bgl), Some(tex_bgl)],
            immediate_size: 0,
        });
        let gbuffer_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-gbuffer-pipeline"),
            layout: Some(&gbuffer_layout),
            vertex: wgpu::VertexState {
                module: &gbuffer_shader,
                entry_point: Some("vs_gbuffer"),
                buffers: &[Some(vertex_layout)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: HDR_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &gbuffer_shader,
                entry_point: Some("fs_gbuffer"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: G_ALBEDO_METAL_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: G_NORMAL_ROUGH_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: G_EMISSIVE_AO_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-deferred-u-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<DeferredLightUniforms>() as u64
                    ),
                },
                count: None,
            }],
        });
        let lights_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-deferred-lights-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let unfilt_tex = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let gbuffer_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-deferred-gbuf-bgl"),
            entries: &[
                unfilt_tex(0),
                unfilt_tex(1),
                unfilt_tex(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-deferred-ubo"),
            contents: bytemuck::bytes_of(&DeferredLightUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-deferred-u-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let init_lights = [GpuLight::zeroed(); MAX_DEFERRED_LIGHTS];
        let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-deferred-lights-ssbo"),
            contents: bytemuck::cast_slice(&init_lights),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let lights_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-deferred-lights-bg"),
            layout: &lights_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: lights_buf.as_entire_binding(),
            }],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-deferred-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });

        let light_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-deferred-light-layout"),
            bind_group_layouts: &[
                Some(&uniform_bgl),
                Some(&lights_bgl),
                Some(&gbuffer_bgl),
                Some(shadow_bgl),
            ],
            immediate_size: 0,
        });
        let light_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-deferred-light-shader"),
            source: wgpu::ShaderSource::Wgsl(DEFERRED_LIGHT_SHADER_WGSL.into()),
        });
        let light_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-deferred-light-pipeline"),
            layout: Some(&light_layout),
            vertex: wgpu::VertexState {
                module: &light_shader,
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
                module: &light_shader,
                entry_point: Some("fs_deferred_light"),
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

        Self {
            gbuffer_pipeline,
            light_pipeline,
            uniform_buf,
            uniform_bg,
            lights_buf,
            lights_bg,
            gbuffer_bgl,
            sampler,
            targets: None,
            next_gen: 1,
            cached_gbuf_bg: None,
        }
    }

    pub fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.width == w && t.height == h)
        {
            return;
        }
        let gen_id = self.next_gen;
        self.next_gen += 1;
        self.targets = Some(GBufferTargets::new(device, w, h, gen_id));
        self.cached_gbuf_bg = None;
    }

    pub fn targets(&self) -> &GBufferTargets {
        self.targets
            .as_ref()
            .expect("ensure_targets must be called before targets")
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(
        &self,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        camera_pos: [f32; 3],
        camera_fwd: Vec3,
        ambient: [f32; 4],
        fog_color_density: [f32; 4],
        lights: &[GpuLight],
        dir_shadow_idx: u32,
        width: u32,
        height: u32,
        gi_enabled: bool,
        gi_intensity: f32,
    ) {
        let count = lights.len().min(MAX_DEFERRED_LIGHTS);
        if count > 0 {
            queue.write_buffer(&self.lights_buf, 0, bytemuck::cast_slice(&lights[..count]));
        }
        let u = DeferredLightUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
            camera_fwd: [camera_fwd.x, camera_fwd.y, camera_fwd.z, 0.0],
            ambient,
            fog_color_density,
            light_params: [count as u32, dir_shadow_idx, width.max(1), height.max(1)],
            gi_params: [
                gi_intensity.max(0.0),
                if gi_enabled { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_light_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        hdr_color_view: &wgpu::TextureView,
        clear_color: wgpu::Color,
        pfx_targets_gen: u64,
        g_normal_rough_view: &wgpu::TextureView,
        hdr_depth_view: &wgpu::TextureView,
        gi_blur_view: &wgpu::TextureView,
        gi_view_gen: u64,
        group3_shadow_ibl_bg: &wgpu::BindGroup,
    ) {
        let targets = self
            .targets
            .as_ref()
            .expect("ensure_targets must be called before encode_light_pass");
        let cache_key = (targets.generation, pfx_targets_gen, gi_view_gen);
        if !self
            .cached_gbuf_bg
            .as_ref()
            .is_some_and(|(k, _)| *k == cache_key)
        {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-deferred-gbuf-bg"),
                layout: &self.gbuffer_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&targets.albedo_metal_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(g_normal_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&targets.emissive_ao_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(hdr_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(gi_blur_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.cached_gbuf_bg = Some((cache_key, bg));
        }

        let gbuf_bg = &self
            .cached_gbuf_bg
            .as_ref()
            .expect("gbuffer bind group populated")
            .1;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-deferred-light-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr_color_view,
                depth_slice: None,
                resolve_target: None,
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
        pass.set_pipeline(&self.light_pipeline);
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_bind_group(1, &self.lights_bg, &[]);
        pass.set_bind_group(2, gbuf_bg, &[]);
        pass.set_bind_group(3, group3_shadow_ibl_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
