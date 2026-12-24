use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::OceanConfig;

use crate::geometry::parse_hex_color_linear;
use crate::postfx::{HDR_COLOR_FORMAT, HDR_DEPTH_FORMAT};

const OCEAN_GRID_SEGS: u32 = 160;

/// Snaps the ocean vertex grid origin to `camera_xz` in integer grid-cell increments so the
/// mesh follows the camera without vertex swimming.
pub fn snap_ocean_grid_center(camera_xz: [f32; 2], extent: f32) -> [f32; 2] {
    let clamped_extent = extent.clamp(4.0, 2000.0);
    let cell = (2.0 * clamped_extent) / OCEAN_GRID_SEGS as f32;
    [
        (camera_xz[0] / cell).floor() * cell,
        (camera_xz[1] / cell).floor() * cell,
    ]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct OceanUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub camera_fwd: [f32; 4],
    /// `xyz` = normalized direction toward sun, `w` = `time_s`.
    pub sun_dir_time: [f32; 4],
    /// `water_level, wave_amplitude, wave_frequency, choppiness`.
    pub wave_params: [f32; 4],
    /// `deep_color.rgb, wind_speed`.
    pub color_deep: [f32; 4],
    /// `shallow_color.rgb, foam_strength`.
    pub color_shallow: [f32; 4],
    /// `absorption, width, height, 0.0`.
    pub foam_abs_params: [f32; 4],
    pub fog_color_density: [f32; 4],
    pub sun_color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<OceanUniforms>() == 272);

const OCEAN_SHADER_WGSL: &str = r#"
struct OceanUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_fwd: vec4<f32>,
    sun_dir_time: vec4<f32>,
    wave_params: vec4<f32>,
    color_deep: vec4<f32>,
    color_shallow: vec4<f32>,
    foam_abs_params: vec4<f32>,
    fog_color_density: vec4<f32>,
    sun_color: vec4<f32>,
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
var<uniform> ocean: OceanUniforms;

@group(1) @binding(0)
var t_scene_copy: texture_2d<f32>;
@group(1) @binding(1)
var t_depth_copy: texture_depth_2d;
@group(1) @binding(2)
var s_linear: sampler;

@group(2) @binding(0)
var t_shadow_array: texture_depth_2d_array;
@group(2) @binding(1)
var s_shadow: sampler_comparison;
@group(2) @binding(2)
var<uniform> shadow_u: ShadowUniforms;
@group(2) @binding(3)
var t_ibl_irradiance: texture_cube<f32>;
@group(2) @binding(4)
var t_ibl_prefilter: texture_cube<f32>;
@group(2) @binding(5)
var t_brdf_lut: texture_2d<f32>;
@group(2) @binding(6)
var s_ibl: sampler;

struct OceanVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) crest: f32,
}

struct OceanFragOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
}

const PI: f32 = 3.14159265359;

struct WaveEval {
    disp: vec3<f32>,
    tangent: vec3<f32>,
    bitangent: vec3<f32>,
}

fn eval_gerstner_waves(base_xz: vec2<f32>, t: f32, amp_base: f32, freq_base: f32, chop_base: f32) -> WaveEval {
    var dirs = array<vec2<f32>, 6>(
        vec2<f32>(0.936, 0.351),
        vec2<f32>(0.422, 0.906),
        vec2<f32>(-0.788, 0.615),
        vec2<f32>(0.682, -0.731),
        vec2<f32>(-0.342, -0.939),
        vec2<f32>(0.984, -0.173),
    );
    var amp_mul = array<f32, 6>(0.42, 0.28, 0.16, 0.08, 0.04, 0.02);
    var freq_mul = array<f32, 6>(1.0, 1.48, 2.27, 3.31, 4.91, 6.73);
    var speed_mul = array<f32, 6>(1.0, 1.24, 1.56, 1.88, 2.21, 2.65);

    var disp = vec3<f32>(0.0);
    var tangent = vec3<f32>(1.0, 0.0, 0.0);
    var bitangent = vec3<f32>(0.0, 0.0, 1.0);

    for (var i = 0; i < 6; i = i + 1) {
        let d = dirs[i];
        let a = amp_base * amp_mul[i];
        let k = max(freq_base * freq_mul[i], 0.01);
        let w = sqrt(9.81 * k) * speed_mul[i];
        let q = clamp(chop_base, 0.0, 1.0) / max(k * max(a, 0.001) * 6.0, 1.0);
        let steep = clamp(q * k * a, 0.0, 0.155);
        let phase = dot(d, base_xz) * k - t * w * 0.45;
        let cp = cos(phase);
        let sp = sin(phase);

        disp.x = disp.x + q * a * d.x * cp;
        disp.z = disp.z + q * a * d.y * cp;
        disp.y = disp.y + a * sp;

        let ka = k * a;
        tangent.x = tangent.x - steep * d.x * d.x * sp;
        tangent.y = tangent.y + d.x * ka * cp;
        tangent.z = tangent.z - steep * d.x * d.y * sp;

        bitangent.x = bitangent.x - steep * d.x * d.y * sp;
        bitangent.y = bitangent.y + d.y * ka * cp;
        bitangent.z = bitangent.z - steep * d.y * d.y * sp;
    }

    var res: WaveEval;
    res.disp = disp;
    res.tangent = tangent;
    res.bitangent = bitangent;
    return res;
}

@vertex
fn vs_ocean(@location(0) local_xz: vec2<f32>) -> OceanVertOut {
    let water_y = ocean.wave_params.x;
    let amp = max(ocean.wave_params.y, 0.0);
    let freq = max(ocean.wave_params.z, 0.01);
    let chop = ocean.wave_params.w;
    let t = ocean.sun_dir_time.w * max(ocean.color_deep.w, 0.0);

    let extent = max(ocean.foam_abs_params.w, 16.0);
    let cell = (2.0 * extent) / 160.0;
    let snap_xz = floor(ocean.camera_pos.xz / cell) * cell;
    let world_base_xz = snap_xz + local_xz;
    let radial = length(world_base_xz - ocean.camera_pos.xz);
    let edge_atten = 1.0 - smoothstep(0.65 * extent, 0.98 * extent, radial);
    let wave = eval_gerstner_waves(world_base_xz, t, amp * edge_atten, freq, chop);
    let wp = vec3<f32>(world_base_xz.x + wave.disp.x, water_y + wave.disp.y, world_base_xz.y + wave.disp.z);
    let raw_n = normalize(cross(wave.bitangent, wave.tangent));
    let n = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), raw_n, edge_atten));

    var out: OceanVertOut;
    out.clip_pos = ocean.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = n;
    out.crest = clamp((wave.disp.y / max(amp, 0.02)) * 0.5 + 0.5, 0.0, 1.0);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.xyx) * 0.1031);
    q = q + vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn noise2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2d(p: vec2<f32>) -> f32 {
    return 0.54 * noise2d(p)
        + 0.28 * noise2d(p * 2.13 + vec2<f32>(7.1, 3.4))
        + 0.18 * noise2d(p * 4.37 + vec2<f32>(19.2, 11.7));
}

fn ripple_height(xz: vec2<f32>, t: f32) -> f32 {
    let uv1 = xz * 1.15 + vec2<f32>(t * 0.42, t * 0.21);
    let uv2 = xz * 2.35 + vec2<f32>(-t * 0.31, t * 0.47);
    return fbm2d(uv1) * 0.6 + fbm2d(uv2) * 0.4;
}

fn rotate_ibl_dir(d: vec3<f32>) -> vec3<f32> {
    let c = shadow_u.ibl_params.z;
    let s = shadow_u.ibl_params.w;
    return vec3<f32>(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = ocean.inv_view_proj * ndc;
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
    let cam_fwd = normalize(ocean.camera_fwd.xyz);
    let view_dist = dot(world_pos - ocean.camera_pos.xyz, cam_fwd);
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

fn dist_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.0001);
}

@fragment
fn fs_ocean(in: OceanVertOut) -> OceanFragOut {
    let dim = vec2<i32>(max(i32(ocean.foam_abs_params.y), 1), max(i32(ocean.foam_abs_params.z), 1));
    let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
    let uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(dim);

    let t = ocean.sun_dir_time.w * max(ocean.color_deep.w, 0.0);
    let eps = 0.08;
    let h0 = ripple_height(in.world_pos.xz, t);
    let hx = ripple_height(in.world_pos.xz + vec2<f32>(eps, 0.0), t);
    let hz = ripple_height(in.world_pos.xz + vec2<f32>(0.0, eps), t);
    let ripple_n = normalize(vec3<f32>((h0 - hx) * 1.4, 1.0, (h0 - hz) * 1.4));
    let base_n = normalize(in.world_normal);
    let n = normalize(vec3<f32>(base_n.x + ripple_n.x * 0.24, max(base_n.y, 0.1), base_n.z + ripple_n.z * 0.24));

    let v = normalize(ocean.camera_pos.xyz - in.world_pos);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let water_dist = length(in.world_pos - ocean.camera_pos.xyz);

    let scene_depth = textureLoad(t_depth_copy, coord, 0);
    var ray_depth = 50.0;
    var vert_depth = 50.0;
    if (scene_depth < 0.99999) {
        let scene_wp = reconstruct_world_pos(uv, scene_depth);
        ray_depth = max(length(scene_wp - ocean.camera_pos.xyz) - water_dist, 0.0);
        vert_depth = max(in.world_pos.y - scene_wp.y, 0.0);
    }
    let eff_depth = min(ray_depth, max(vert_depth * 1.65 + 0.05, ray_depth * 0.22));

    let refr_offset = n.xz * min(ray_depth * 0.025, 0.02);
    let refr_uv_cand = clamp(uv + refr_offset, vec2<f32>(0.0), vec2<f32>(1.0));
    let refr_coord = clamp(vec2<i32>(refr_uv_cand * vec2<f32>(dim)), vec2<i32>(0), dim - vec2<i32>(1));
    let refr_depth_check = textureLoad(t_depth_copy, refr_coord, 0);
    let use_refr = refr_depth_check >= in.clip_pos.z;
    let refr_uv = select(uv, refr_uv_cand, use_refr);
    let scene_col = max(textureSampleLevel(t_scene_copy, s_linear, refr_uv, 0.0).rgb, vec3<f32>(0.0));

    let absorption = max(ocean.foam_abs_params.x, 0.01);
    let deep_col = ocean.color_deep.rgb;
    let shallow_col = ocean.color_shallow.rgb;
    let transmit = exp(-absorption * eff_depth);
    let tint = mix(shallow_col, deep_col, clamp(1.0 - exp(-absorption * 0.65 * eff_depth), 0.0, 1.0));
    let refracted_body = mix(tint, scene_col * mix(vec3<f32>(1.0), shallow_col * 1.45, 0.35), clamp(transmit * 0.88, 0.0, 0.88));

    let refl_dir = normalize(vec3<f32>(reflect(-v, n).x, max(reflect(-v, n).y, 0.03), reflect(-v, n).z));
    var sky_refl = mix(vec3<f32>(0.42, 0.56, 0.72), vec3<f32>(0.10, 0.22, 0.44), clamp(refl_dir.y, 0.0, 1.0));
    if (shadow_u.ibl_params.x > 0.001) {
        sky_refl = textureSampleLevel(t_ibl_prefilter, s_ibl, rotate_ibl_dir(refl_dir), 0.45).rgb * shadow_u.ibl_params.x;
    }

    let fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);
    var col = mix(refracted_body, sky_refl, clamp(fresnel * 0.85, 0.0, 0.92));

    let sun_dir = normalize(ocean.sun_dir_time.xyz);
    let dir_strength = clamp(shadow_u.dir_extra.x, 0.0, 1.0);
    let csm = sample_csm_shadow(in.world_pos, base_n, sun_dir);
    let shadow_fac = mix(1.0 - dir_strength, 1.0, csm);

    let ndotl = max(dot(n, sun_dir), 0.0);
    let h = normalize(v + sun_dir);
    let ndoth = max(dot(n, h), 0.0);
    let spec = dist_ggx(ndoth, 0.055) * fresnel * ndotl * shadow_fac;
    col = col + ocean.sun_color.rgb * ocean.sun_color.a * spec * 0.35;

    let foam_uv = in.world_pos.xz * 1.35;
    let foam_warp = vec2<f32>(
        fbm2d(foam_uv * 0.55 + vec2<f32>(t * 0.14, -t * 0.09)),
        fbm2d(foam_uv * 0.55 + vec2<f32>(-t * 0.11, t * 0.17) + vec2<f32>(5.2, 1.3)),
    );
    let warped_uv = foam_uv + (foam_warp - vec2<f32>(0.5)) * 1.85;
    let foam_noise = fbm2d(warped_uv + vec2<f32>(t * 0.16, -t * 0.11));
    let foam_detail = fbm2d(warped_uv * 2.6 - vec2<f32>(t * 0.22, t * 0.15));
    let combined_foam = foam_noise * 0.65 + foam_detail * 0.35;
    let contact_depth = min(eff_depth, ray_depth * 0.65);
    let warped_depth = max(contact_depth + (combined_foam - 0.5) * 0.55, 0.0);
    let shore_mask = 1.0 - smoothstep(0.02, 1.45, warped_depth);
    let lap_band = smoothstep(0.05, 0.35, warped_depth)
        * (1.0 - smoothstep(0.35, 1.10, warped_depth))
        * smoothstep(0.42, 0.78, foam_detail)
        * 0.38;
    let shore_foam = shore_mask
        * smoothstep(0.24, 0.66, combined_foam + (1.0 - smoothstep(0.0, 0.45, warped_depth)) * 0.48 + lap_band);
    let crest_foam = smoothstep(0.68, 0.98, in.crest) * smoothstep(0.38, 0.78, combined_foam) * 0.62;
    let foam = clamp((shore_foam + crest_foam) * max(ocean.color_shallow.w, 0.0), 0.0, 1.0);
    let foam_lit = ocean.sun_color.rgb * (0.45 + 0.55 * ndotl * shadow_fac);
    col = mix(col, foam_lit * 0.96, foam);

    let fog_d = ocean.fog_color_density.w;
    if (fog_d > 0.0) {
        let fog_factor = clamp(1.0 - exp(-fog_d * water_dist), 0.0, 1.0);
        col = mix(col, ocean.fog_color_density.rgb, fog_factor);
    }

    let extent = max(ocean.foam_abs_params.w, 16.0);
    let radial = length(in.world_pos.xz - ocean.camera_pos.xz);
    let horizon_blend = smoothstep(0.65 * extent, 0.98 * extent, radial);
    if (horizon_blend > 0.001) {
        let sky_ray = normalize(in.world_pos - ocean.camera_pos.xyz);
        var h_col = sky_refl;
        if (shadow_u.ibl_params.x > 0.001) {
            h_col = textureSampleLevel(t_ibl_prefilter, s_ibl, rotate_ibl_dir(sky_ray), 0.0).rgb * shadow_u.ibl_params.x;
        }
        if (fog_d > 0.0) {
            let horizon_t = exp(-abs(sky_ray.y) * 6.0);
            let fog_mix = clamp((1.0 - exp(-fog_d * 35.0)) * horizon_t, 0.0, 0.85);
            h_col = mix(h_col, ocean.fog_color_density.rgb, fog_mix);
        }
        col = mix(col, max(h_col, vec3<f32>(0.0)), horizon_blend);
    }

    var out: OceanFragOut;
    out.color = vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
    // Target 1 write_mask is empty; SSAO/SSR never corrupt ocean wave surface normals.
    out.normal_rough = vec4<f32>(0.0, 0.0, -1.0, 0.0);
    return out;
}
"#;

struct OceanCopies {
    width: u32,
    height: u32,
    scene_tex: wgpu::Texture,
    depth_tex: wgpu::Texture,
    bg: wgpu::BindGroup,
}

pub struct OceanPass {
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    copy_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    pipeline: wgpu::RenderPipeline,
    cached_extent_bits: u32,
    grid_vb: Option<wgpu::Buffer>,
    grid_ib: Option<wgpu::Buffer>,
    index_count: u32,
    copies: Option<OceanCopies>,
}

impl OceanPass {
    pub fn new(device: &wgpu::Device, shadow_bgl: &wgpu::BindGroupLayout) -> Self {
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-ocean-u-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<OceanUniforms>() as u64),
                },
                count: None,
            }],
        });
        let copy_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-ocean-copy-bgl"),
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
                        sample_type: wgpu::TextureSampleType::Depth,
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
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-ocean-ubo"),
            contents: bytemuck::bytes_of(&OceanUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-ocean-u-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-ocean-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-ocean-layout"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&copy_bgl), Some(shadow_bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-ocean-shader"),
            source: wgpu::ShaderSource::Wgsl(OCEAN_SHADER_WGSL.into()),
        });
        const ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
        let vlayout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[f32; 2]>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRS,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-ocean-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_ocean"),
                buffers: &[Some(vlayout)],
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
                module: &shader,
                entry_point: Some("fs_ocean"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: HDR_COLOR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: HDR_COLOR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::empty(),
                    }),
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            uniform_buf,
            uniform_bg,
            copy_bgl,
            sampler,
            pipeline,
            cached_extent_bits: 0,
            grid_vb: None,
            grid_ib: None,
            index_count: 0,
            copies: None,
        }
    }

    pub fn ensure_grid(&mut self, device: &wgpu::Device, extent: f32) {
        let clamped = extent.clamp(4.0, 2000.0);
        let bits = clamped.to_bits();
        if self.grid_vb.is_some() && self.cached_extent_bits == bits {
            return;
        }
        let segs = OCEAN_GRID_SEGS;
        let stride = segs + 1;
        let mut verts = Vec::with_capacity((stride * stride) as usize);
        let mut indices = Vec::with_capacity((segs * segs * 6) as usize);
        for z in 0..=segs {
            let fz = (z as f32 / segs as f32 * 2.0 - 1.0) * clamped;
            for x in 0..=segs {
                let fx = (x as f32 / segs as f32 * 2.0 - 1.0) * clamped;
                verts.push([fx, fz]);
            }
        }
        for z in 0..segs {
            for x in 0..segs {
                let a = z * stride + x;
                let b = a + stride;
                indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        self.grid_vb = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("zulvox-ocean-grid-vb"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            }),
        );
        self.grid_ib = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("zulvox-ocean-grid-ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
        );
        self.index_count = indices.len() as u32;
        self.cached_extent_bits = bits;
    }

    pub fn ensure_copies(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self
            .copies
            .as_ref()
            .is_some_and(|c| c.width == w && c.height == h)
        {
            return;
        }
        let scene_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ocean-scene-copy"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ocean-depth-copy"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let scene_view = scene_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-ocean-copy-bg"),
            layout: &self.copy_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.copies = Some(OceanCopies {
            width: w,
            height: h,
            scene_tex,
            depth_tex,
            bg,
        });
    }

    pub fn copy_scene_and_depth(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src_hdr_color: &wgpu::Texture,
        src_hdr_depth: &wgpu::Texture,
    ) {
        let Some(copies) = self.copies.as_ref() else {
            return;
        };
        let extent = wgpu::Extent3d {
            width: copies.width,
            height: copies.height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_texture(
            src_hdr_color.as_image_copy(),
            copies.scene_tex.as_image_copy(),
            extent,
        );
        encoder.copy_texture_to_texture(
            src_hdr_depth.as_image_copy(),
            copies.depth_tex.as_image_copy(),
            extent,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_uniforms(
        &self,
        queue: &wgpu::Queue,
        cfg: &OceanConfig,
        view_proj: Mat4,
        camera_pos: [f32; 3],
        camera_fwd: Vec3,
        sun_dir_to_sun: Vec3,
        sun_color_intensity: [f32; 4],
        time_s: f32,
        fog_color_density: [f32; 4],
        width: u32,
        height: u32,
    ) {
        let deep = parse_hex_color_linear(&cfg.deep_color);
        let shallow = parse_hex_color_linear(&cfg.shallow_color);
        let sun = sun_dir_to_sun.normalize_or(Vec3::new(0.45, 0.72, 0.52).normalize());
        let fwd = camera_fwd.normalize_or(Vec3::NEG_Z);
        let u = OceanUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
            camera_fwd: [fwd.x, fwd.y, fwd.z, 0.0],
            sun_dir_time: [sun.x, sun.y, sun.z, time_s],
            wave_params: [
                cfg.water_level,
                cfg.wave_amplitude.max(0.0),
                cfg.wave_frequency.max(0.01),
                cfg.choppiness.clamp(0.0, 1.0),
            ],
            color_deep: [deep[0], deep[1], deep[2], cfg.wind_speed.max(0.0)],
            color_shallow: [
                shallow[0],
                shallow[1],
                shallow[2],
                cfg.foam_strength.max(0.0),
            ],
            foam_abs_params: [
                cfg.absorption.max(0.01),
                width.max(1) as f32,
                height.max(1) as f32,
                cfg.extent.clamp(4.0, 2000.0),
            ],
            fog_color_density,
            sun_color: sun_color_intensity,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    pub fn encode_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hdr_color_view: &wgpu::TextureView,
        g_normal_rough_view: &wgpu::TextureView,
        hdr_depth_view: &wgpu::TextureView,
        group3_shadow_ibl_bg: &wgpu::BindGroup,
    ) {
        let (Some(vb), Some(ib), Some(copies)) = (
            self.grid_vb.as_ref(),
            self.grid_ib.as_ref(),
            self.copies.as_ref(),
        ) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-ocean-pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: hdr_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: g_normal_rough_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: hdr_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_bind_group(1, &copies.bg, &[]);
        pass.set_bind_group(2, group3_shadow_ibl_bg, &[]);
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocean_grid_snaps_to_camera_xz_in_cell_increments() {
        let extent = 320.0_f32;
        let cell = (2.0 * extent) / OCEAN_GRID_SEGS as f32; // 4.0m
        assert!((cell - 4.0).abs() < 1e-5);

        let s0 = snap_ocean_grid_center([1.2, 3.7], extent);
        let s1 = snap_ocean_grid_center([2.9, 0.5], extent);
        assert_eq!(s0, [0.0, 0.0]);
        assert_eq!(s1, [0.0, 0.0]);

        let s2 = snap_ocean_grid_center([4.1, -0.2], extent);
        assert_eq!(s2, [4.0, -4.0]);

        assert!(OCEAN_SHADER_WGSL.contains("length(in.world_pos.xz - ocean.camera_pos.xz)"));
        assert!(OCEAN_SHADER_WGSL.contains("smoothstep(0.65 * extent, 0.98 * extent, radial)"));
        assert!(!OCEAN_SHADER_WGSL.contains("sin(contact_depth * 14.0"));
    }

    #[test]
    fn ocean_shader_validates_with_naga_wgpu() {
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
                label: Some("zulvox-ocean-test-dev"),
                ..Default::default()
            }))
        else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("OCEAN_SHADER_WGSL"),
            source: wgpu::ShaderSource::Wgsl(OCEAN_SHADER_WGSL.into()),
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            panic!("OCEAN_SHADER_WGSL validation failed: {err}");
        }
    }
}
