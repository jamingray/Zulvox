pub const PBR_SHADER_WGSL: &str = r#"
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

struct HdrFragmentOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
}

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> VertexOut {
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

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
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
            let offset = vec2<f32>(f32(ox), f32(oy)) * step;
            let tap_uv = clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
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
    let fwd_len = length(frame.camera_fwd.xyz);
    let cam_fwd = select(
        vec3<f32>(0.0, 0.0, -1.0),
        frame.camera_fwd.xyz / max(fwd_len, 1e-6),
        fwd_len > 1e-5,
    );
    let view_dist = dot(world_pos - frame.camera_pos.xyz, cam_fwd);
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

fn sample_spot_shadow(
    slot: i32,
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    l_dir: vec3<f32>,
) -> f32 {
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

fn sample_point_shadow(
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    l_dir: vec3<f32>,
) -> f32 {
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

fn shade_pbr(in: VertexOut, apply_tonemap: bool) -> HdrFragmentOut {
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

    if (d.pbr_flags.z >= 0.5) {
        if (albedo_rgba.a < 0.01) {
            discard;
        }
        var out2d: HdrFragmentOut;
        out2d.color = vec4<f32>(albedo_rgba.rgb, albedo_rgba.a);
        // Mark unlit 2D sprites/tilemaps with negative roughness so SSAO/SSR skip them.
        out2d.normal_rough = vec4<f32>(0.0, 0.0, -1.0, 0.0);
        return out2d;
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

    let base_metallic = clamp(d.pbr_flags.x, 0.0, 1.0);
    let base_roughness = clamp(d.pbr_flags.y, 0.05, 1.0);
    let metallic = clamp(mix(base_metallic, mr_sample.b, use_mr), 0.0, 1.0);
    let roughness = clamp(mix(base_roughness, mr_sample.g, use_mr), 0.05, 1.0);
    let ao = mix(1.0, ao_sample.r, use_ao);

    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let f0 = mix(vec3<f32>(0.04), albedo_rgba.rgb, metallic);
    let count = frame.light_count_pad.x;
    let receive_shadow = d.entity_id_pad.y != 0u;
    let dir_shadow_idx = min(
        min(u32(max(frame.shadow_extra.y, 0.0)), select(0u, count - 1u, count > 0u)),
        7u,
    );
    let dir_strength = clamp(shadow_u.dir_extra.x, 0.0, 1.0);

    var lo = vec3<f32>(0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let light = frame.lights[i];
        let kind = light.pos_kind.w;
        var l_dir = normalize(-light.dir_range.xyz);
        var atten = 1.0;

        if (kind > 0.5) {
            let to_light = light.pos_kind.xyz - in.world_pos;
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
                let csm = sample_csm_shadow(in.world_pos, geom_normal, l_dir);
                light_shadow = mix(1.0 - dir_strength, 1.0, csm);
            } else if (kind > 1.5) {
                if (shadow_u.spot_meta[0].x > 0.5 && u32(round(shadow_u.spot_meta[0].y)) == i) {
                    let s = sample_spot_shadow(0, in.world_pos, geom_normal, l_dir);
                    light_shadow = mix(1.0 - clamp(shadow_u.spot_meta[0].w, 0.0, 1.0), 1.0, s);
                } else if (shadow_u.spot_meta[1].x > 0.5 && u32(round(shadow_u.spot_meta[1].y)) == i) {
                    let s = sample_spot_shadow(1, in.world_pos, geom_normal, l_dir);
                    light_shadow = mix(1.0 - clamp(shadow_u.spot_meta[1].w, 0.0, 1.0), 1.0, s);
                }
            } else if (kind > 0.5 && shadow_u.point_meta.x > 0.5 && u32(round(shadow_u.point_meta.y)) == i) {
                let p = sample_point_shadow(in.world_pos, geom_normal, l_dir);
                light_shadow = mix(1.0 - clamp(shadow_u.point_meta.w, 0.0, 1.0), 1.0, p);
            }
        }

        lo = lo + (kd * albedo_rgba.rgb / PI + spec) * radiance * n_dot_l * light_shadow;
    }

    // Hemisphere ambient fill keeps shadowed faces legible, modulated by material AO.
    let hemi = n.y * 0.5 + 0.5;
    let ambient_col = frame.ambient.rgb * frame.ambient.a * mix(0.45, 1.15, hemi);
    let em_tex = mix(vec3<f32>(1.0), em_sample.rgb, use_em);
    var ambient_term = ambient_col * albedo_rgba.rgb * ao;
    if (shadow_u.ibl_params.x > 0.0001) {
        let n_dot_v = max(dot(n, v), 0.0);
        let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, roughness);
        let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
        let irradiance = textureSampleLevel(
            t_ibl_irradiance,
            s_ibl,
            rotate_ibl_dir(n),
            0.0,
        ).rgb;
        let prefiltered = textureSampleLevel(
            t_ibl_prefilter,
            s_ibl,
            rotate_ibl_dir(reflect(-v, n)),
            roughness * shadow_u.ibl_params.y,
        ).rgb;
        let brdf = textureSampleLevel(
            t_brdf_lut,
            s_ibl,
            vec2<f32>(n_dot_v, roughness),
            0.0,
        ).rg;
        let ibl_ambient = (kd_ibl * irradiance * albedo_rgba.rgb
            + prefiltered * (f_ibl * brdf.x + vec3<f32>(brdf.y)))
            * shadow_u.ibl_params.x
            * ao;
        ambient_term = ambient_term * 0.25 + ibl_ambient;
    }
    var color = ambient_term + lo + d.emissive_factor.rgb * em_tex;

    let fog_density = frame.fog_color_density.w;
    if (fog_density > 0.0) {
        let dist = length(frame.camera_pos.xyz - in.world_pos);
        let fog_factor = 1.0 - exp(-fog_density * dist);
        color = mix(color, frame.fog_color_density.rgb, clamp(fog_factor, 0.0, 1.0));
    }

    var out: HdrFragmentOut;
    if (apply_tonemap && frame.shadow_extra.z <= 0.5) {
        out.color = vec4<f32>(aces_tonemap(color), albedo_rgba.a);
    } else {
        out.color = vec4<f32>(color, albedo_rgba.a);
    }
    out.normal_rough = vec4<f32>(oct_encode(n), roughness, metallic);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return shade_pbr(in, true).color;
}

@fragment
fn fs_main_hdr(in: VertexOut) -> HdrFragmentOut {
    return shade_pbr(in, false);
}
"#;

pub const ID_DEPTH_SHADER_WGSL: &str = r#"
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

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_depth_m: f32,
    @location(1) @interpolate(flat) entity_id: u32,
}

struct IdDepthOut {
    @location(0) id: u32,
    @location(1) depth_m: f32,
}

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> VertexOut {
    let d = draws[instance_idx];
    let wp = d.model * vec4<f32>(in.pos, 1.0);
    var out: VertexOut;
    out.clip_pos = frame.view_proj * wp;
    out.view_depth_m = dot(wp.xyz - frame.camera_pos.xyz, frame.camera_fwd.xyz);
    out.entity_id = d.entity_id_pad.x;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> IdDepthOut {
    var out: IdDepthOut;
    out.id = in.entity_id;
    out.depth_m = in.view_depth_m;
    return out;
}
"#;
