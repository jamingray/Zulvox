//! Canonical custom WGSL surface shader contract, composition wrapper, templates,
//! and parameter packing for Zulvox M7.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::Serialize;

/// Canonical WGSL `SurfaceInput` struct definition passed to user `shade_surface`.
pub const SURFACE_INPUT_WGSL: &str = r#"struct SurfaceInput {
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    view_dir: vec3<f32>,
    uv: vec2<f32>,
    base_color: vec4<f32>,
    albedo_tex: vec4<f32>,
    time_s: f32,
    metallic: f32,
    roughness: f32,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    p3: vec4<f32>,
}"#;

/// Wraps a user WGSL snippet defining `fn shade_surface(in: SurfaceInput) -> vec4<f32>`
/// inside the canonical Zulvox v1.3.0 PBR frame/draw/material bindings, unified CSM + spot + point
/// shadow array and IBL cubemap bindings (`@group(3)` with 7 bindings and `textureSampleCompareLevel`),
/// vertex stage, fog, emissive, linear HDR MRT output (`fs_main_hdr`), and single-target output (`fs_main`).
///
/// Exact 16-byte-aligned uniform/storage layout:
/// - `GpuLight` (64 bytes, align 16):
///   - `0..16`:  `pos_kind: vec4<f32>`
///   - `16..32`: `dir_range: vec4<f32>`
///   - `32..48`: `color_intensity: vec4<f32>`
///   - `48..64`: `spot_pad: vec4<f32>`
/// - `FrameUniforms` (768 bytes, align 16):
///   - `0..64`:    `view_proj: mat4x4<f32>`
///   - `64..80`:   `camera_pos: vec4<f32>`
///   - `80..96`:   `camera_fwd: vec4<f32>`
///   - `96..112`:  `ambient: vec4<f32>`
///   - `112..128`: `fog_color_density: vec4<f32>`
///   - `128..144`: `light_count_pad: vec4<u32>`
///   - `144..160`: `time_params: vec4<f32>` (`x = time_s`, `y = dt_s`, `z = tick`, `w = reserved`)
///   - `160..672`: `lights: array<GpuLight, 8>` (8 * 64 = 512 bytes)
///   - `672..736`: `light_view_proj: mat4x4<f32>`
///   - `736..752`: `shadow_params: vec4<f32>` (`x = enabled (0/1)`, `y = bias`, `z = normal_bias`, `w = texel_step * softness`)
///   - `752..768`: `shadow_extra: vec4<f32>` (`x = strength`, `y = shadow_light_index`, `z = hdr_output (0/1)`, `w = reserved`)
/// - `DrawUniform` (272 bytes, align 16):
///   - `0..64`:    `model: mat4x4<f32>`
///   - `64..128`:  `normal_mat: mat4x4<f32>`
///   - `128..144`: `base_color: vec4<f32>`
///   - `144..160`: `pbr_flags: vec4<f32>` (`x = metallic`, `y = roughness`, `z = unlit_2d`, `w = use_texture`)
///   - `160..176`: `entity_id_pad: vec4<u32>` (`x = entity_id`, `y = receive_shadow (0/1)`, `z/w = reserved`)
///   - `176..240`: `custom_params: array<vec4<f32>, 4>` (4 * 16 = 64 bytes)
///   - `240..256`: `emissive_factor: vec4<f32>` (`rgb = linear emissive * strength`, `w = normal_scale`)
///   - `256..272`: `map_flags: vec4<f32>` (`x = use_normal_map`, `y = use_mr_map`, `z = use_emissive_map`, `w = use_ao_map`)
/// - `ShadowUniforms` (832 bytes, align 16):
///   - `0..192`:   `csm_view_proj: array<mat4x4<f32>, 3>` (3 * 64 = 192 bytes)
///   - `192..208`: `csm_splits: vec4<f32>` (`xyz = cascade split view distances`, `w = max_distance`)
///   - `208..336`: `spot_view_proj: array<mat4x4<f32>, 2>` (2 * 64 = 128 bytes)
///   - `336..368`: `spot_meta: array<vec4<f32>, 2>` (2 * 16 = 32 bytes)
///   - `368..752`: `point_view_proj: array<mat4x4<f32>, 6>` (6 * 64 = 384 bytes)
///   - `752..768`: `point_meta: vec4<f32>`
///   - `768..784`: `point_pos_range: vec4<f32>`
///   - `784..800`: `dir_meta: vec4<f32>` (`x = cascade_count (1..=3)`)
///   - `800..816`: `dir_extra: vec4<f32>`
///   - `816..832`: `ibl_params: vec4<f32>` (`x = ibl_intensity` (`0.0` when disabled), `y = max_prefilter_lod`, `z = cos(rotation_rad)`, `w = sin(rotation_rad)`)
/// - `oct_encode(n)` returns signed octahedral coordinates in `[-1.0, 1.0]^2` for `HdrFragmentOut.normal_rough.xy`.
pub fn compose_custom_pbr_wgsl(user_wgsl: &str) -> String {
    format!(
        r#"
struct GpuLight {{
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_pad: vec4<f32>,
}}

struct FrameUniforms {{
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
}}

struct DrawUniform {{
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_flags: vec4<f32>,
    entity_id_pad: vec4<u32>,
    custom_params: array<vec4<f32>, 4>,
    emissive_factor: vec4<f32>,
    map_flags: vec4<f32>,
}}

struct ShadowUniforms {{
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
}}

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

struct VertexIn {{
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}}

struct VertexOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) vert_color: vec4<f32>,
    @location(4) @interpolate(flat) draw_idx: u32,
}}

struct HdrFragmentOut {{
    @location(0) color: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
}}

{SURFACE_INPUT_WGSL}

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> VertexOut {{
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
}}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {{
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}}

fn oct_encode(n: vec3<f32>) -> vec2<f32> {{
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {{
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }}
    return p;
}}

fn perturb_normal(
    world_pos: vec3<f32>,
    base_normal: vec3<f32>,
    uv: vec2<f32>,
    normal_tex: vec3<f32>,
    normal_scale: f32,
) -> vec3<f32> {{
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
    let perturbed = normalize(t * (invmax * map_n.x) + b * (invmax * map_n.y) + base_normal * map_n.z);
    return select(base_normal, perturbed, safe);
}}

fn sample_shadow_layer_pcf(
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    l_dir: vec3<f32>,
    light_vp: mat4x4<f32>,
    layer: i32,
    bias: f32,
    normal_bias: f32,
    step: f32,
) -> f32 {{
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

    if (!in_bounds) {{
        return 1.0;
    }}

    var sum = 0.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {{
        for (var ox = -1; ox <= 1; ox = ox + 1) {{
            let offset = vec2<f32>(f32(ox), f32(oy)) * step;
            let tap_uv = clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
            sum = sum + textureSampleCompareLevel(t_shadow_array, s_shadow, tap_uv, layer, safe_z);
        }}
    }}
    return sum / 9.0;
}}

fn sample_csm_shadow(world_pos: vec3<f32>, world_normal: vec3<f32>, l_dir: vec3<f32>) -> f32 {{
    if (frame.shadow_params.x <= 0.5) {{
        return 1.0;
    }}
    let bias = frame.shadow_params.y;
    let normal_bias = frame.shadow_params.z;
    let step = frame.shadow_params.w;
    let cascade_count = clamp(i32(round(shadow_u.dir_meta.x)), 1, 3);
    let fwd_len = length(frame.camera_fwd.xyz);
    let cam_fwd = select(
        vec3<f32>(0.0, 0.0, -1.0),
        frame.camera_fwd.xyz / max(fwd_len, 1e-6),
        fwd_len > 1e-5,
    );
    let view_dist = dot(world_pos - frame.camera_pos.xyz, cam_fwd);
    var layer = 0;
    if (cascade_count > 1 && view_dist > shadow_u.csm_splits.x) {{
        layer = 1;
    }}
    if (cascade_count > 2 && view_dist > shadow_u.csm_splits.y) {{
        layer = 2;
    }}
    var vp = shadow_u.csm_view_proj[0];
    if (layer == 1) {{
        vp = shadow_u.csm_view_proj[1];
    }} else if (layer == 2) {{
        vp = shadow_u.csm_view_proj[2];
    }}
    return sample_shadow_layer_pcf(
        world_pos,
        world_normal,
        l_dir,
        vp,
        layer,
        bias,
        normal_bias,
        step,
    );
}}

fn rotate_ibl_dir(d: vec3<f32>) -> vec3<f32> {{
    let c = shadow_u.ibl_params.z;
    let s = shadow_u.ibl_params.w;
    return vec3<f32>(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {{
    let max_gloss = vec3<f32>(1.0 - roughness);
    return f0 + (max(max_gloss, f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}}

// --- Begin user surface shader ---
{user_wgsl}
// --- End user surface shader ---

fn shade_custom_internal(in: VertexOut, apply_tonemap: bool) -> HdrFragmentOut {{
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
    let base_normal = normalize(in.world_normal);
    let mapped_normal = perturb_normal(
        in.world_pos,
        base_normal,
        in.uv,
        normal_sample.rgb,
        d.emissive_factor.w,
    );
    let world_normal = select(base_normal, mapped_normal, use_normal > 0.5);
    let base_metallic = clamp(d.pbr_flags.x, 0.0, 1.0);
    let base_roughness = clamp(d.pbr_flags.y, 0.05, 1.0);
    let metallic = clamp(mix(base_metallic, mr_sample.b, use_mr), 0.0, 1.0);
    let roughness = clamp(mix(base_roughness, mr_sample.g, use_mr), 0.05, 1.0);
    let ao = mix(1.0, ao_sample.r, use_ao);

    var surf: SurfaceInput;
    surf.world_pos = in.world_pos;
    surf.world_normal = world_normal;
    surf.view_dir = normalize(frame.camera_pos.xyz - in.world_pos);
    surf.uv = in.uv;
    surf.base_color = d.base_color * in.vert_color;
    surf.albedo_tex = mix(vec4<f32>(1.0), tex_sample, use_tex);
    surf.time_s = frame.time_params.x;
    surf.metallic = metallic;
    surf.roughness = roughness;
    surf.p0 = d.custom_params[0];
    surf.p1 = d.custom_params[1];
    surf.p2 = d.custom_params[2];
    surf.p3 = d.custom_params[3];

    let shaded = shade_surface(surf);
    if (d.pbr_flags.z >= 0.5) {{
        if (shaded.a < 0.01) {{
            discard;
        }}
        var out_2d: HdrFragmentOut;
        out_2d.color = vec4<f32>(shaded.rgb, clamp(shaded.a, 0.0, 1.0));
        out_2d.normal_rough = vec4<f32>(0.0, 0.0, -1.0, 0.0);
        return out_2d;
    }}
    var color = shaded.rgb * ao;

    let light_count = frame.light_count_pad.x;
    let safe_idx = min(
        min(u32(max(frame.shadow_extra.y, 0.0)), select(0u, light_count - 1u, light_count > 0u)),
        7u,
    );
    let raw_l = -frame.lights[safe_idx].dir_range.xyz;
    let l_len = length(raw_l);
    let l_dir = select(vec3<f32>(0.0, 1.0, 0.0), raw_l / max(l_len, 1e-6), l_len > 1e-5);
    let shadow = sample_csm_shadow(surf.world_pos, surf.world_normal, l_dir);
    let apply_shadow = d.entity_id_pad.y != 0u && frame.shadow_params.x > 0.5 && light_count > 0u;
    let shadow_factor = select(1.0, mix(1.0 - frame.shadow_extra.x * 0.45, 1.0, shadow), apply_shadow);
    color = color * shadow_factor;

    if (shadow_u.ibl_params.x > 0.0) {{
        let v = surf.view_dir;
        let ndotv = max(dot(world_normal, v), 0.0);
        let r = reflect(-v, world_normal);
        let albedo_lin = max(surf.base_color.rgb * surf.albedo_tex.rgb, vec3<f32>(0.0));
        let f0 = mix(vec3<f32>(0.04), clamp(albedo_lin, vec3<f32>(0.0), vec3<f32>(1.0)), metallic);
        let f = fresnel_schlick_roughness(ndotv, f0, roughness);
        let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
        let irr = textureSampleLevel(t_ibl_irradiance, s_ibl, rotate_ibl_dir(world_normal), 0.0).rgb;
        let prefiltered = textureSampleLevel(
            t_ibl_prefilter,
            s_ibl,
            rotate_ibl_dir(r),
            roughness * shadow_u.ibl_params.y,
        ).rgb;
        let brdf = textureSampleLevel(t_brdf_lut, s_ibl, vec2<f32>(ndotv, roughness), 0.0).rg;
        let ibl_spec = prefiltered * (f * brdf.x + vec3<f32>(brdf.y));
        let ibl_diff = irr * albedo_lin * kd;
        color = color + (ibl_diff * 0.25 + ibl_spec * 0.5) * shadow_u.ibl_params.x * ao;
    }}

    let em_tex = mix(vec3<f32>(1.0), em_sample.rgb, use_em);
    color = color + d.emissive_factor.rgb * em_tex;

    let fog_density = frame.fog_color_density.w;
    if (fog_density > 0.0) {{
        let dist = length(frame.camera_pos.xyz - in.world_pos);
        let fog_factor = 1.0 - exp(-fog_density * dist);
        color = mix(color, frame.fog_color_density.rgb, clamp(fog_factor, 0.0, 1.0));
    }}

    var out: HdrFragmentOut;
    if (apply_tonemap && frame.shadow_extra.z <= 0.5) {{
        out.color = vec4<f32>(aces_tonemap(color), clamp(shaded.a, 0.0, 1.0));
    }} else {{
        out.color = vec4<f32>(color, clamp(shaded.a, 0.0, 1.0));
    }}
    out.normal_rough = vec4<f32>(oct_encode(world_normal), roughness, metallic);
    return out;
}}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {{
    return shade_custom_internal(in, true).color;
}}

@fragment
fn fs_main_hdr(in: VertexOut) -> HdrFragmentOut {{
    return shade_custom_internal(in, false);
}}
"#
    )
}

/// Metadata describing a built-in sandboxed custom WGSL shader template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ShaderTemplateMeta {
    pub name: &'static str,
    pub summary: &'static str,
    pub params: &'static [&'static str],
}

static SHADER_TEMPLATES: &[ShaderTemplateMeta] = &[
    ShaderTemplateMeta {
        name: "crystal_pulse",
        summary: "Faceted Fresnel crystal glow with pulsing emissive wave.",
        params: &["p0: pulse RGBA", "p1: [speed, fresnelPower, glow, _]"],
    },
    ShaderTemplateMeta {
        name: "hologram_scan",
        summary: "Translucent hologram with scrolling scanlines and rim highlight.",
        params: &[
            "p0: tint RGBA",
            "p1: [scanDensity, scanSpeed, rimPower, opacity]",
        ],
    },
    ShaderTemplateMeta {
        name: "lava_flow",
        summary: "Animated molten rock crust with flowing magma cracks.",
        params: &[
            "p0: hot RGBA",
            "p1: crust RGBA",
            "p2: [flowSpeed, scale, sharpness, glow]",
        ],
    },
    ShaderTemplateMeta {
        name: "toon_rim",
        summary: "Cel-shaded stepped diffuse lighting with crisp Fresnel rim.",
        params: &[
            "p0: rim RGBA",
            "p1: [bands, rimPower, rimStrength, ambientFill]",
        ],
    },
];

const TEMPLATE_CRYSTAL_PULSE: &str = r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let speed = select(in.p1.x, 2.2, in.p1.x == 0.0);
    let power = select(in.p1.y, 3.0, in.p1.y <= 0.0);
    let glow = select(in.p1.z, 1.6, in.p1.z <= 0.0);
    let pulse_col = select(in.p0.rgb, vec3<f32>(0.35, 0.85, 1.0), length(in.p0.rgb) < 0.001);
    let rim = pow(max(1.0 - ndotv, 0.0), power);
    let wave = 0.5 + 0.5 * sin(in.time_s * speed + in.world_pos.y * 2.5);
    let base = in.base_color.rgb * in.albedo_tex.rgb;
    let key_dir = normalize(vec3<f32>(0.45, 0.85, 0.35));
    let diff = max(dot(n, key_dir), 0.0) * 0.65 + 0.25;
    let rgb = base * diff + pulse_col * (rim * glow + wave * 0.35 * glow);
    return vec4<f32>(rgb, in.base_color.a * in.albedo_tex.a);
}
"#;

const TEMPLATE_HOLOGRAM_SCAN: &str = r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let tint = select(in.p0.rgb, vec3<f32>(0.18, 0.92, 0.98), length(in.p0.rgb) < 0.001);
    let density = select(in.p1.x, 24.0, in.p1.x <= 0.0);
    let speed = select(in.p1.y, 3.0, in.p1.y == 0.0);
    let rim_power = select(in.p1.z, 2.2, in.p1.z <= 0.0);
    let opacity = select(in.p1.w, 0.72, in.p1.w <= 0.0);
    let scan = 0.5 + 0.5 * sin(in.world_pos.y * density - in.time_s * speed);
    let stripe = smoothstep(0.35, 0.95, scan);
    let rim = pow(max(1.0 - ndotv, 0.0), rim_power);
    let flicker = 0.92 + 0.08 * sin(in.time_s * 17.0);
    let base = in.base_color.rgb * in.albedo_tex.rgb;
    let rgb = mix(base * 0.25, tint, 0.75) * (0.45 + 0.75 * stripe + rim * 1.4) * flicker;
    let alpha = clamp((0.35 + 0.65 * max(rim, stripe * 0.6)) * opacity, 0.1, 1.0);
    return vec4<f32>(rgb, alpha);
}
"#;

const TEMPLATE_LAVA_FLOW: &str = r#"fn lava_wave(p: vec2<f32>, t: f32) -> f32 {
    var acc = 0.0;
    var freq = 1.0;
    var amp = 0.55;
    for (var i = 0; i < 3; i = i + 1) {
        let sx = sin(p.x * freq + t * (0.6 + f32(i) * 0.25));
        let sy = cos(p.y * freq - t * (0.45 + f32(i) * 0.2));
        acc = acc + (sx * sy) * amp;
        freq = freq * 2.05;
        amp = amp * 0.5;
    }
    return acc * 0.5 + 0.5;
}

fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let hot = select(in.p0.rgb, vec3<f32>(1.0, 0.42, 0.06), length(in.p0.rgb) < 0.001);
    let crust = select(in.p1.rgb, vec3<f32>(0.11, 0.07, 0.06), length(in.p1.rgb) < 0.001);
    let speed = select(in.p2.x, 1.0, in.p2.x == 0.0);
    let scale = select(in.p2.y, 1.6, in.p2.y <= 0.0);
    let sharpness = select(in.p2.z, 2.2, in.p2.z <= 0.0);
    let glow = select(in.p2.w, 1.8, in.p2.w <= 0.0);
    let flow_p = in.world_pos.xz * scale + in.uv * 0.5;
    let n = normalize(in.world_normal);
    let h = lava_wave(flow_p, in.time_s * speed);
    let crack = pow(clamp(h, 0.0, 1.0), sharpness);
    let key_dir = normalize(vec3<f32>(0.4, 0.9, 0.2));
    let rock_lit = crust * (0.45 + 0.55 * max(dot(n, key_dir), 0.0));
    let rgb = mix(rock_lit, hot * glow, crack);
    return vec4<f32>(rgb, in.base_color.a * in.albedo_tex.a);
}
"#;

const TEMPLATE_TOON_RIM: &str = r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let rim_col = select(in.p0.rgb, vec3<f32>(0.95, 0.97, 1.0), length(in.p0.rgb) < 0.001);
    let bands = select(in.p1.x, 3.0, in.p1.x < 1.0);
    let rim_power = select(in.p1.y, 3.5, in.p1.y <= 0.0);
    let rim_strength = select(in.p1.z, 0.75, in.p1.z <= 0.0);
    let ambient = select(in.p1.w, 0.28, in.p1.w <= 0.0);
    let key_dir = normalize(vec3<f32>(0.45, 0.85, 0.35));
    let ndotl = max(dot(n, key_dir), 0.0);
    let stepped = floor(ndotl * bands + 0.001) / max(bands, 1.0);
    let rim = pow(max(1.0 - clamp(dot(n, v), 0.0, 1.0), 0.0), rim_power);
    let rim_mask = smoothstep(0.4, 0.6, rim);
    let base = in.base_color.rgb * in.albedo_tex.rgb;
    let rgb = base * (ambient + (1.0 - ambient) * stepped) + rim_col * rim_mask * rim_strength;
    return vec4<f32>(rgb, in.base_color.a * in.albedo_tex.a);
}
"#;

/// Lists all built-in custom WGSL shader templates.
pub fn list_shader_templates() -> Vec<ShaderTemplateMeta> {
    SHADER_TEMPLATES.to_vec()
}

/// Returns the WGSL surface shader source for a built-in template name.
pub fn shader_template_source(name: &str) -> Option<&'static str> {
    match name {
        "crystal_pulse" => Some(TEMPLATE_CRYSTAL_PULSE),
        "hologram_scan" => Some(TEMPLATE_HOLOGRAM_SCAN),
        "lava_flow" => Some(TEMPLATE_LAVA_FLOW),
        "toon_rim" => Some(TEMPLATE_TOON_RIM),
        _ => None,
    }
}

/// Packs up to 4 custom shader parameters into `DrawUniform.custom_params`.
///
/// Explicit keys `"p0"`, `"p1"`, `"p2"`, and `"p3"` bind directly to slots `0..=3`.
/// Remaining keys fill unset slots deterministically in sorted `BTreeMap` order.
pub fn pack_shader_params(params: &BTreeMap<String, [f32; 4]>) -> [[f32; 4]; 4] {
    const RESERVED: [&str; 4] = ["p0", "p1", "p2", "p3"];
    let mut out = [[0.0; 4]; 4];
    let mut filled = [false; 4];

    for (idx, key) in RESERVED.iter().enumerate() {
        if let Some(val) = params.get(*key) {
            out[idx] = *val;
            filled[idx] = true;
        }
    }

    for (key, val) in params {
        if RESERVED.contains(&key.as_str()) {
            continue;
        }
        let Some(slot) = filled.iter().position(|&used| !used) else {
            break;
        };
        out[slot] = *val;
        filled[slot] = true;
    }

    out
}

/// Renders documentation for `zulvox://docs/shader-wgsl`.
pub fn render_shader_wgsl_docs() -> String {
    let mut out = String::new();
    out.push_str("# Zulvox Custom WGSL Surface Shaders\n\n");
    out.push_str(
        "Attach a custom surface shader to any 3D mesh by declaring a `scene.assets` entry with `\"kind\": \"shader\"` and referencing that **asset key** in `mesh.shader` (do NOT put a raw `.wgsl` file path directly in `mesh.shader`). Optionally pass `mesh.shaderParams` (`Record<string, [number, number, number, number]>`).\n\n\
Example:\n\n```json\n{\n  \"assets\": {\n    \"shader_pulse\": { \"kind\": \"shader\", \"path\": \"shaders/pulse.shader.wgsl\" }\n  },\n  \"entities\": [{\n    \"components\": {\n      \"mesh\": { \"asset\": \"builtin:box\", \"shader\": \"shader_pulse\" }\n    }\n  }]\n}\n```\n\n\
Zulvox wraps your snippet with the canonical PBR vertex stage, `FrameUniforms` (768 bytes, including directional shadow parameters), \
`DrawUniform` (272 bytes, with `entity_id_pad.y` = `receive_shadow`, `emissive_factor`, and `map_flags`), \
`@group(2)` PBR material bindings (7 slots: `t_albedo`, `s_albedo`, `t_normal`, `t_mr`, `t_emissive`, `t_ao`, `s_pbr`), \
`@group(3)` unified CSM + spot + point shadow and IBL bindings (7 slots: `t_shadow_array: texture_depth_2d_array`, `s_shadow: sampler_comparison`, `shadow_u: ShadowUniforms` at 832 bytes with `ibl_params` at bytes `816..832`, `t_ibl_irradiance: texture_cube<f32>`, `t_ibl_prefilter: texture_cube<f32>`, `t_brdf_lut: texture_2d<f32>`, `s_ibl: sampler`; using `textureSampleCompareLevel` in `sample_csm_shadow` / `sample_shadow_layer_pcf` and `textureSampleLevel` when `shadow_u.ibl_params.x > 0.0`), \
fog, `oct_encode`, and dual entry points `fs_main` (single target, ACES tonemap when `shadow_extra.z <= 0.5`) and `fs_main_hdr` (`HdrFragmentOut` MRT with linear HDR color and octahedral normal + roughness + metallic).\n\n",
    );
    out.push_str("## Entry Point Contract\n\n");
    out.push_str("Define:\n\n```wgsl\nfn shade_surface(in: SurfaceInput) -> vec4<f32>\n```\n\n");
    out.push_str("`SurfaceInput` definition:\n\n```wgsl\n");
    out.push_str(SURFACE_INPUT_WGSL);
    out.push_str("\n```\n\n");
    out.push_str("## Parameter Packing\n\n");
    out.push_str(
        "Keys `p0`..`p3` map directly to `in.p0`..`in.p3` (`DrawUniform.custom_params[0..4]`). \
Any additional keys fill remaining unset slots in deterministic sorted key order (up to 4 vec4 slots total).\n\n",
    );
    out.push_str("## Sandbox Restrictions\n\n");
    out.push_str(
        "User surface shaders are validated offline with `naga` (`wgsl-in`) and must NOT declare:\n\
- `@compute`, `@vertex`, `@fragment`\n\
- `@group`, `@binding`\n\
- `var<storage`, `var<uniform`, `var<workgroup`\n\
- `texture_storage_`, `atomic<`\n\
- unbounded raw `loop {` (use bounded `for (...)` loops instead)\n\n",
    );
    out.push_str("## Built-in Templates\n\n");
    for tpl in SHADER_TEMPLATES {
        out.push_str(&format!(
            "- `{}` — {} Params: {}\n",
            tpl.name,
            tpl.summary,
            tpl.params.join(", ")
        ));
    }
    out.push_str("\n## 2D Sprite Custom Shaders & Palette LUTs\n\n");
    out.push_str(
        "Attach a `\"kind\": \"shader\"` asset key to `sprite.shader` with optional `sprite.shaderParams` (`p0`..`p3`). \
In the unlit-2D branch (`d.pbr_flags.z >= 0.5`), `shade_surface(surf)` is returned directly with alpha blending (discarding fragments with `shaded.a < 0.01`), bypassing 3D lighting, shadows, IBL, fog, and ACES tonemapping.\n\n\
For indexed palette swaps without a custom shader, assign a 1D palette LUT texture asset key to `sprite.paletteLut` (sampled by the sprite's red channel in the standard 2D sprite shader). Swap palettes at runtime via `entity.setSpritePalette(assetKey | null)`.\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_docs_explain_asset_key_contract() {
        let docs = render_shader_wgsl_docs();
        assert!(
            docs.contains("scene.assets"),
            "docs should mention scene.assets"
        );
        assert!(
            docs.contains("\"kind\": \"shader\""),
            "docs should show kind: shader example"
        );
    }
}
