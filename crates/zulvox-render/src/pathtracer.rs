//! Progressive hardware DXR 1.1 path tracer + multi-pass À-Trous SVGF denoiser.
//!
//! Reuses `DxrPass`'s BLAS/TLAS (`&wgpu::Tlas`), `instance_buf`, `vertex_buf`, and `index_buf`
//! with zero duplicate BVH builds. All illumination buffers run in full `Rgba32Float` precision
//! and are read via integer `textureLoad` (no filtering sampler is bound to `Rgba32Float`).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::DxrConfig;

use crate::dxr::DxrMeshDraw;
use crate::postfx::HDR_COLOR_FORMAT;
use crate::renderer::GpuLight;

pub const MAX_EMISSIVE_EMITTERS: usize = 64;
const MAX_PT_LIGHTS: usize = 48;
const MAX_ATROUS_PASSES: usize = 5;
const GBUF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const ILLUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const RR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const RR_SCALAR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const RR_MVEC_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Emissive area-light entry extracted from opaque `DxrMeshDraw` items (64 B, `storage<read>`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DxrEmissiveEmitter {
    /// World-space box center `.xyz`, approximate total surface area `.w`.
    pub center_area: [f32; 4],
    /// Axis-aligned world-space half extents `.xyz`, padding `.w`.
    pub half_extents_pad: [f32; 4],
    /// Linear emissive radiance `.rgb`, scalar power weight `.w` (`luminance * area`).
    pub emissive_power: [f32; 4],
    /// `[instance_idx, 0, 0, 0]`.
    pub inst_id_pad: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<DxrEmissiveEmitter>() == 64);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PtUniforms {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir_enabled: [f32; 4],
    sun_color_intensity: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    frame_dims: [u32; 4], // [width, height, spp, frame_index]
    pt_params: [u32; 4],  // [bounces, acc_frames, light_count, emissive_count]
    pt_extra: [u32; 4],   // [mis_emissive, svgf_enabled, scene_changed, pad]
    pt_scalars: [f32; 4], // [max_dist, total_emissive_power, primary_max_dist, 0]
    ibl_params: [f32; 4], // [ibl_intensity, max_prefilter_lod, cos_rot, sin_rot]
    lights: [GpuLight; MAX_PT_LIGHTS],
}

const _: () = assert!(std::mem::size_of::<PtUniforms>() == 3424);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TemporalUniforms {
    dims_flags: [u32; 4], // [width, height, reset_history, svgf_enabled]
    params: [f32; 4],     // [alpha_min_moving, normal_thresh, depth_thresh, rough_thresh]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AtrousUniforms {
    dims_step: [u32; 4], // [width, height, step, pass_idx]
    params: [f32; 4],    // [phi_normal, phi_depth, phi_luma_start, phi_luma_end]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ModulateUniforms {
    dims: [u32; 4], // [width, height, 0, 0]
    fog_color_density: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RrPackUniforms {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    dims: [u32; 4],    // [width, height, 0, 0]
    scalars: [f32; 4], // [max_dist, 0, 0, 0]
    fog_color_density: [f32; 4],
}

/// Read-only path-traced G-buffer and noisy HDR guide textures for native NVIDIA DLSS-RR.
pub struct PtDlssRrGuides<'a> {
    pub color: &'a wgpu::Texture,
    pub diff_albedo: &'a wgpu::Texture,
    pub spec_albedo: &'a wgpu::Texture,
    pub normal_roughness: &'a wgpu::Texture,
    pub linear_depth: &'a wgpu::Texture,
    pub spec_hit_distance: &'a wgpu::Texture,
    pub motion_vectors: &'a wgpu::Texture,
    pub width: u32,
    pub height: u32,
}

const PT_TRACE_WGSL: &str = r#"
enable wgpu_ray_query;

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_pad: vec4<f32>,
}

struct PtUniforms {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_enabled: vec4<f32>,
    sun_color_intensity: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    frame_dims: vec4<u32>,
    pt_params: vec4<u32>,
    pt_extra: vec4<u32>,
    pt_scalars: vec4<f32>,
    ibl_params: vec4<f32>,
    lights: array<GpuLight, 48>,
}

struct DxrVertex {
    pos_pad: vec4<f32>,
    normal_pad: vec4<f32>,
    color: vec4<f32>,
}

struct DxrInstanceMeta {
    albedo_metallic: vec4<f32>,
    emissive_roughness: vec4<f32>,
    normal_row0: vec4<f32>,
    normal_row1: vec4<f32>,
    normal_row2: vec4<f32>,
    mesh_info: vec4<u32>,
    tex_indices: vec4<u32>,
}

struct DxrEmissiveEmitter {
    center_area: vec4<f32>,
    half_extents_pad: vec4<f32>,
    emissive_power: vec4<f32>,
    inst_id_pad: vec4<u32>,
}

@group(0) @binding(0) var<uniform> u: PtUniforms;
@group(0) @binding(1) var tlas: acceleration_structure;
@group(0) @binding(2) var<storage, read> instances: array<DxrInstanceMeta>;
@group(0) @binding(3) var<storage, read> vertices: array<DxrVertex>;
@group(0) @binding(4) var<storage, read> indices: array<u32>;
@group(0) @binding(5) var<storage, read> emitters: array<DxrEmissiveEmitter>;

@group(1) @binding(0) var out_albedo: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var out_gbuf: texture_storage_2d<rgba32float, write>;
@group(1) @binding(2) var out_diff_raw: texture_storage_2d<rgba32float, write>;
@group(1) @binding(3) var out_spec_raw: texture_storage_2d<rgba32float, write>;
@group(1) @binding(4) var out_motion: texture_storage_2d<rgba16float, write>;
@group(1) @binding(5) var out_reflected_gbuf: texture_storage_2d<rgba32float, write>;

@group(2) @binding(0) var t_tex_bank: texture_2d_array<f32>;
@group(2) @binding(1) var s_tex_bank: sampler;
@group(2) @binding(2) var t_ibl_prefilter: texture_cube<f32>;
@group(2) @binding(3) var s_ibl: sampler;
@group(2) @binding(4) var t_hdr_src: texture_2d<f32>;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3<f32>(0.0)) + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const MIRROR_ROUGHNESS: f32 = 0.10;

fn sanitize_vec3(c: vec3<f32>, max_val: f32) -> vec3<f32> {
    let ok = (c.x == c.x) && (c.y == c.y) && (c.z == c.z);
    return clamp(select(vec3<f32>(0.0), c, ok), vec3<f32>(0.0), vec3<f32>(max_val));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        let ox = (1.0 - abs(p.y)) * sx;
        let oy = (1.0 - abs(p.x)) * sy;
        p.x = ox;
        p.y = oy;
    }
    return p;
}

fn pcg_hash(v: u32) -> u32 {
    var state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed) * (1.0 / 4294967296.0);
}

// Low-discrepancy Cranley-Patterson shifted R2 sequence for variance-reduced primary sampling.
fn r2_sample(pix_hash: u32, idx: u32) -> vec2<f32> {
    let shift = vec2<f32>(
        f32(pix_hash & 0xFFFFu) * (1.0 / 65536.0),
        f32(pix_hash >> 16u) * (1.0 / 65536.0),
    );
    let fi = f32(idx);
    return fract(shift + vec2<f32>(fi * 0.7548776662466927, fi * 0.5698402909980532));
}

fn build_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.99);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

fn cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(clamp(u1, 0.0, 1.0));
    let phi = TWO_PI * u2;
    let basis = build_basis(n);
    let z = sqrt(max(1.0 - u1, 0.0));
    return normalize(basis[0] * (r * cos(phi)) + basis[1] * (r * sin(phi)) + basis[2] * z);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn d_ggx(ndh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn smith_lambda(ndx: f32, alpha: f32) -> f32 {
    let c = max(ndx, 1e-4);
    let a2 = alpha * alpha;
    let tan2 = max((1.0 - c * c) / (c * c), 0.0);
    return 0.5 * (-1.0 + sqrt(1.0 + a2 * tan2));
}

fn g1_smith(ndx: f32, alpha: f32) -> f32 {
    return 1.0 / (1.0 + smith_lambda(ndx, alpha));
}

// Heitz (2018) GGX Visible Normal Distribution Function sampling.
fn sample_ggx_vndf(n: vec3<f32>, v: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let basis = build_basis(n);
    let ve = vec3<f32>(dot(v, basis[0]), dot(v, basis[1]), max(dot(v, basis[2]), 1e-4));
    let vh = normalize(vec3<f32>(alpha * ve.x, alpha * ve.y, max(ve.z, 1e-4)));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq),
        lensq > 1e-7,
    );
    let t2 = cross(vh, t1);
    let r = sqrt(clamp(u1, 0.0, 1.0));
    let phi = TWO_PI * u2;
    let t_1 = r * cos(phi);
    var t_2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    t_2 = (1.0 - s) * sqrt(max(1.0 - t_1 * t_1, 0.0)) + s * t_2;
    let nh = t_1 * t1 + t_2 * t2 + sqrt(max(1.0 - t_1 * t_1 - t_2 * t_2, 0.0)) * vh;
    let ne = normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(nh.z, 0.0)));
    return normalize(basis[0] * ne.x + basis[1] * ne.y + basis[2] * ne.z);
}

fn pdf_ggx_vndf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, alpha: f32) -> f32 {
    let ndv = dot(n, v);
    let ndl = dot(n, l);
    if (ndv <= 1e-4 || ndl <= 1e-4) {
        return 0.0;
    }
    let h_raw = v + l;
    let h_len = length(h_raw);
    if (h_len < 1e-5) {
        return 0.0;
    }
    let h = h_raw / h_len;
    let ndh = max(dot(n, h), 0.0);
    return d_ggx(ndh, alpha) * g1_smith(ndv, alpha) / max(4.0 * ndv, 1e-5);
}

fn eval_ggx_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, alpha: f32) -> vec3<f32> {
    let ndv = max(dot(n, v), 1e-4);
    let ndl = max(dot(n, l), 1e-4);
    let h_raw = v + l;
    let h_len = length(h_raw);
    if (h_len < 1e-5) {
        return vec3<f32>(0.0);
    }
    let h = h_raw / h_len;
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);
    let d = d_ggx(ndh, alpha);
    let g2 = 1.0 / (1.0 + smith_lambda(ndv, alpha) + smith_lambda(ndl, alpha));
    let f = fresnel_schlick(vdh, f0);
    return min(f * (d * g2 / max(4.0 * ndv * ndl, 1e-4)), vec3<f32>(8.0));
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    return a2 / max(a2 + b2, 1e-8);
}

fn sky_radiance(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let horizon = max(u.ambient_ground.rgb, vec3<f32>(0.008, 0.012, 0.022)) * max(u.ambient_sky.w, 0.15);
    let zenith = max(u.ambient_sky.rgb, vec3<f32>(0.006, 0.010, 0.025)) * max(u.ambient_sky.w, 0.20);
    var col = mix(horizon, zenith, pow(clamp(d.y, 0.0, 1.0), 0.65));
    if (d.y < 0.0) {
        col = mix(horizon, horizon * 0.35, clamp(-d.y, 0.0, 1.0));
    }
    if (u.sun_dir_enabled.w > 0.5) {
        let s = max(dot(d, normalize(u.sun_dir_enabled.xyz)), 0.0);
        col = col + u.sun_color_intensity.rgb * u.sun_color_intensity.w * (pow(s, 96.0) * 1.6 + pow(s, 12.0) * 0.12);
    }
    return sanitize_vec3(col, 24.0);
}

fn rotate_ibl_dir(d: vec3<f32>) -> vec3<f32> {
    let c = u.ibl_params.z;
    let s = u.ibl_params.w;
    return vec3<f32>(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

fn env_radiance(dir: vec3<f32>, lod: f32) -> vec3<f32> {
    if ((u.pt_extra.w & 2u) != 0u) {
        let rdir = rotate_ibl_dir(normalize(dir));
        let max_lod = max(u.ibl_params.y, 0.0);
        let ibl_c = textureSampleLevel(t_ibl_prefilter, s_ibl, rdir, clamp(lod, 0.0, max_lod)).rgb
            * max(u.ibl_params.x, 0.0);
        return sanitize_vec3(ibl_c, 24.0);
    }
    return sky_radiance(dir);
}

fn candidate_alpha_pass(inst_id: u32, prim_idx: u32, bary: vec2<f32>) -> bool {
    let inst_count = arrayLength(&instances);
    if (inst_count == 0u) {
        return true;
    }
    let safe_inst = min(inst_id, inst_count - 1u);
    let inst_meta = instances[safe_inst];
    let tex_flags = inst_meta.tex_indices.w;
    if ((tex_flags & 16u) == 0u) {
        return true;
    }
    let v_off = inst_meta.mesh_info.x;
    let i_off = inst_meta.mesh_info.y;
    let tri_count = max(inst_meta.mesh_info.z, 1u);
    let safe_prim = min(prim_idx, tri_count - 1u);

    let idx_len = arrayLength(&indices);
    let vert_len = arrayLength(&vertices);
    let base_i = i_off + safe_prim * 3u;
    let i0 = min(v_off + indices[min(base_i + 0u, idx_len - 1u)], vert_len - 1u);
    let i1 = min(v_off + indices[min(base_i + 1u, idx_len - 1u)], vert_len - 1u);
    let i2 = min(v_off + indices[min(base_i + 2u, idx_len - 1u)], vert_len - 1u);

    let v0 = vertices[i0];
    let v1 = vertices[i1];
    let v2 = vertices[i2];
    let w0 = 1.0 - bary.x - bary.y;
    let w1 = bary.x;
    let w2 = bary.y;

    let uv0 = vec2<f32>(v0.pos_pad.w, v0.normal_pad.w);
    let uv1 = vec2<f32>(v1.pos_pad.w, v1.normal_pad.w);
    let uv2 = vec2<f32>(v2.pos_pad.w, v2.normal_pad.w);
    let hit_uv = fract(uv0 * w0 + uv1 * w1 + uv2 * w2);

    var alpha = v0.color.a * w0 + v1.color.a * w1 + v2.color.a * w2;
    if ((tex_flags & 1u) != 0u) {
        alpha = alpha * textureSampleLevel(t_tex_bank, s_tex_bank, hit_uv, i32(inst_meta.tex_indices.x), 0.0).a;
    }
    let cutoff = f32(inst_meta.mesh_info.w & 0xFFFFu) / 65535.0;
    return alpha >= cutoff;
}

fn trace_occluded(origin: vec3<f32>, dir: vec3<f32>, tmax: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(
        &rq,
        tlas,
        RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.015, max(tmax, 0.05), origin, dir),
    );
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE
            && candidate_alpha_pass(cand.instance_custom_data, cand.primitive_index, cand.barycentrics)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let hit = rayQueryGetCommittedIntersection(&rq);
    return hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE;
}

// Visibility ray for emissive area-light NEE that ignores self-intersection on the target emitter box.
fn trace_occluded_skip(origin: vec3<f32>, dir: vec3<f32>, tmax: f32, skip_inst: u32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(
        &rq,
        tlas,
        RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.015, max(tmax, 0.05), origin, dir),
    );
    while (rayQueryProceed(&rq)) {
        let cand = rayQueryGetCandidateIntersection(&rq);
        if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE
            && cand.instance_custom_data != skip_inst
            && candidate_alpha_pass(cand.instance_custom_data, cand.primitive_index, cand.barycentrics)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
        return false;
    }
    return hit.instance_custom_data != skip_inst;
}

struct HitSurface {
    hit: bool,
    pos: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    emissive: vec3<f32>,
    metallic: f32,
    roughness: f32,
    t: f32,
    inst_id: u32,
    is_custom: bool,
}

fn decode_hit(origin: vec3<f32>, dir: vec3<f32>, t: f32, inst_id: u32, prim_idx: u32, bary: vec2<f32>) -> HitSurface {
    var surf: HitSurface;
    surf.hit = true;
    surf.pos = origin + dir * t;
    surf.t = t;
    surf.inst_id = inst_id;

    let inst_count = arrayLength(&instances);
    let safe_inst = min(inst_id, inst_count - 1u);
    let inst_meta = instances[safe_inst];
    let v_off = inst_meta.mesh_info.x;
    let i_off = inst_meta.mesh_info.y;
    let tri_count = max(inst_meta.mesh_info.z, 1u);
    let safe_prim = min(prim_idx, tri_count - 1u);

    let idx_len = arrayLength(&indices);
    let vert_len = arrayLength(&vertices);
    let base_i = i_off + safe_prim * 3u;
    let i0 = min(v_off + indices[min(base_i + 0u, idx_len - 1u)], vert_len - 1u);
    let i1 = min(v_off + indices[min(base_i + 1u, idx_len - 1u)], vert_len - 1u);
    let i2 = min(v_off + indices[min(base_i + 2u, idx_len - 1u)], vert_len - 1u);

    let v0 = vertices[i0];
    let v1 = vertices[i1];
    let v2 = vertices[i2];
    let w0 = 1.0 - bary.x - bary.y;
    let w1 = bary.x;
    let w2 = bary.y;

    let local_n = v0.normal_pad.xyz * w0 + v1.normal_pad.xyz * w1 + v2.normal_pad.xyz * w2;
    let wn_raw = vec3<f32>(
        dot(inst_meta.normal_row0.xyz, local_n),
        dot(inst_meta.normal_row1.xyz, local_n),
        dot(inst_meta.normal_row2.xyz, local_n),
    );
    let wn_len = length(wn_raw);
    var wn = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw / max(wn_len, 1e-5), wn_len > 1e-5);
    // Keep incoming-hemisphere orientation unconditionally so curved meshes never invert inward.
    if (dot(wn, -dir) < 0.0) {
        wn = -wn;
    }

    let vcol = v0.color.rgb * w0 + v1.color.rgb * w1 + v2.color.rgb * w2;
    let uv0 = vec2<f32>(v0.pos_pad.w, v0.normal_pad.w);
    let uv1 = vec2<f32>(v1.pos_pad.w, v1.normal_pad.w);
    let uv2 = vec2<f32>(v2.pos_pad.w, v2.normal_pad.w);
    let hit_uv = fract(uv0 * w0 + uv1 * w1 + uv2 * w2);
    let tex_flags = inst_meta.tex_indices.w;

    var albedo = inst_meta.albedo_metallic.rgb * vcol;
    if ((tex_flags & 1u) != 0u) {
        let tex_srgb = textureSampleLevel(t_tex_bank, s_tex_bank, hit_uv, i32(inst_meta.tex_indices.x), 0.0).rgb;
        albedo = albedo * srgb_to_linear(tex_srgb);
    }
    var metallic = clamp(inst_meta.albedo_metallic.a, 0.0, 1.0);
    var roughness = clamp(inst_meta.emissive_roughness.a, 0.04, 1.0);
    if ((tex_flags & 2u) != 0u) {
        let mr = textureSampleLevel(t_tex_bank, s_tex_bank, hit_uv, i32(inst_meta.tex_indices.y), 0.0);
        roughness = clamp(roughness * mr.g, 0.04, 1.0);
        metallic = clamp(metallic * mr.b, 0.0, 1.0);
    }
    var emissive = inst_meta.emissive_roughness.rgb;
    if ((tex_flags & 4u) != 0u) {
        let em_srgb = textureSampleLevel(t_tex_bank, s_tex_bank, hit_uv, i32(inst_meta.tex_indices.z), 0.0).rgb;
        emissive = emissive * srgb_to_linear(em_srgb);
    }
    surf.normal = wn;
    surf.albedo = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    surf.metallic = metallic;
    surf.roughness = roughness;
    surf.emissive = sanitize_vec3(emissive, 24.0);
    surf.is_custom = (tex_flags & 8u) != 0u;
    return surf;
}

struct LightSplit {
    diff: vec3<f32>,
    spec: vec3<f32>,
}

// shadow_mode: 0u = analytic (no shadow rays), 1u = directional sun shadow only, 2u = all lights shadowed.
fn eval_direct_lights_split(surf: HitSurface, view_dir: vec3<f32>, eval_spec: bool, shadow_mode: u32) -> LightSplit {
    var out = LightSplit(vec3<f32>(0.0), vec3<f32>(0.0));
    let n = surf.normal;
    let origin = surf.pos + n * 0.02;
    let ndv = max(dot(n, view_dir), 1e-4);
    let f0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
    let fres = fresnel_schlick(ndv, f0);
    let diff_col = surf.albedo * (1.0 - surf.metallic) * (vec3<f32>(1.0) - fres);
    let alpha = max(surf.roughness * surf.roughness, 0.0025);
    let max_dist = max(u.pt_scalars.x, 4.0);
    let l_count = min(u.pt_params.z, 48u);

    for (var i = 0u; i < 48u; i = i + 1u) {
        if (i >= l_count) {
            break;
        }
        let light = u.lights[i];
        let kind = i32(round(light.pos_kind.w));
        let l_rgb = light.color_intensity.rgb * max(light.color_intensity.a, 0.0);
        var l_dir = vec3<f32>(0.0, 1.0, 0.0);
        var atten = 1.0;
        var dist_to_light = max_dist;

        if (kind == 0) {
            l_dir = normalize(-light.dir_range.xyz);
        } else {
            let to_l = light.pos_kind.xyz - surf.pos;
            let d = length(to_l);
            let range = max(light.dir_range.w, 0.5);
            if (d >= range || d < 1e-4) {
                continue;
            }
            l_dir = to_l / d;
            let light_radius = min(0.80, d * 0.30);
            dist_to_light = max(d - light_radius, 0.05);
            let fall = clamp(1.0 - d / range, 0.0, 1.0);
            atten = (fall * fall) / (1.0 + 0.09 * d + 0.032 * d * d);
            if (kind == 2) {
                let spot_cos = dot(-l_dir, normalize(light.dir_range.xyz));
                let outer_c = light.spot_pad.x;
                let inner_c = min(outer_c + 0.15, 0.999);
                atten = atten * clamp((spot_cos - outer_c) / max(inner_c - outer_c, 0.001), 0.0, 1.0);
            }
        }

        let ndl = max(dot(n, l_dir), 0.0);
        if (ndl <= 0.0 || atten <= 0.001) {
            continue;
        }
        let do_shadow = shadow_mode == 2u || (shadow_mode == 1u && kind == 0);
        if (do_shadow && trace_occluded(origin, l_dir, dist_to_light)) {
            continue;
        }

        let rad = l_rgb * (atten * ndl);
        out.diff = out.diff + diff_col * (1.0 / PI) * rad;
        if (eval_spec) {
            out.spec = out.spec + eval_ggx_spec(n, view_dir, l_dir, f0, alpha) * rad;
        }
    }
    out.diff = sanitize_vec3(out.diff, 12.0);
    out.spec = sanitize_vec3(out.spec, 12.0);
    return out;
}

fn emitter_visible_area(em: DxrEmissiveEmitter, from_pos: vec3<f32>) -> f32 {
    let half = max(em.half_extents_pad.xyz, vec3<f32>(0.02));
    let rel = from_pos - em.center_area.xyz;
    let vx = select(0.0, 1.0, abs(rel.x) > half.x + 0.005);
    let vy = select(0.0, 1.0, abs(rel.y) > half.y + 0.005);
    let vz = select(0.0, 1.0, abs(rel.z) > half.z + 0.005);
    return vx * (4.0 * half.y * half.z)
        + vy * (4.0 * half.x * half.z)
        + vz * (4.0 * half.x * half.y);
}

fn emitter_nee_pdf_for_hit(ro: vec3<f32>, rd: vec3<f32>, hit_t: f32, hit_n: vec3<f32>, hit_inst: u32) -> f32 {
    if (u.pt_extra.x == 0u) {
        return 0.0;
    }
    let e_count = min(u.pt_params.w, 64u);
    let total_power = u.pt_scalars.y;
    if (e_count == 0u || total_power <= 1e-5) {
        return 0.0;
    }
    let cos_emit = max(dot(hit_n, -rd), 0.0);
    if (cos_emit < 0.02) {
        return 0.0;
    }
    for (var i = 0u; i < 64u; i = i + 1u) {
        if (i >= e_count) {
            break;
        }
        let em = emitters[i];
        if (em.inst_id_pad.x == hit_inst) {
            let vis_area = emitter_visible_area(em, ro);
            if (vis_area <= 1e-4) {
                return 0.0;
            }
            let p_sel = max(em.emissive_power.w / total_power, 1e-5);
            return p_sel * (hit_t * hit_t) / max(cos_emit * vis_area, 1e-4);
        }
    }
    return 0.0;
}

fn eval_emissive_nee_split(
    surf: HitSurface,
    view_dir: vec3<f32>,
    allow_diff: bool,
    allow_spec: bool,
    use_combined_mis: bool,
    spec_prob: f32,
    seed: ptr<function, u32>,
) -> LightSplit {
    var out = LightSplit(vec3<f32>(0.0), vec3<f32>(0.0));
    if (u.pt_extra.x == 0u) {
        return out;
    }
    let e_count = min(u.pt_params.w, 64u);
    let total_power = u.pt_scalars.y;
    if (e_count == 0u || total_power <= 1e-5) {
        return out;
    }

    // Power-proportional emitter selection.
    let pick_target = rand01(seed) * total_power;
    var accum_p = 0.0;
    var chosen = 0u;
    for (var i = 0u; i < 64u; i = i + 1u) {
        if (i >= e_count) {
            break;
        }
        accum_p = accum_p + emitters[i].emissive_power.w;
        chosen = i;
        if (accum_p >= pick_target) {
            break;
        }
    }

    let em = emitters[chosen];
    let p_sel = max(em.emissive_power.w / total_power, 1e-5);
    let half = max(em.half_extents_pad.xyz, vec3<f32>(0.02));
    let rel = surf.pos - em.center_area.xyz;

    let ax = select(0.0, 4.0 * half.y * half.z, abs(rel.x) > half.x + 0.005);
    let ay = select(0.0, 4.0 * half.x * half.z, abs(rel.y) > half.y + 0.005);
    let az = select(0.0, 4.0 * half.x * half.y, abs(rel.z) > half.z + 0.005);
    let vis_area = ax + ay + az;
    if (vis_area <= 1e-4) {
        return out;
    }

    let face_pick = rand01(seed) * vis_area;
    let u1 = rand01(seed) * 2.0 - 1.0;
    let u2 = rand01(seed) * 2.0 - 1.0;
    var sample_pos = em.center_area.xyz;
    var face_n = vec3<f32>(0.0, 1.0, 0.0);
    if (face_pick < ax) {
        let sx = select(-1.0, 1.0, rel.x >= 0.0);
        face_n = vec3<f32>(sx, 0.0, 0.0);
        sample_pos = sample_pos + vec3<f32>(sx * half.x, u1 * half.y, u2 * half.z);
    } else if (face_pick < ax + ay) {
        let sy = select(-1.0, 1.0, rel.y >= 0.0);
        face_n = vec3<f32>(0.0, sy, 0.0);
        sample_pos = sample_pos + vec3<f32>(u1 * half.x, sy * half.y, u2 * half.z);
    } else {
        let sz = select(-1.0, 1.0, rel.z >= 0.0);
        face_n = vec3<f32>(0.0, 0.0, sz);
        sample_pos = sample_pos + vec3<f32>(u1 * half.x, u2 * half.y, sz * half.z);
    }

    let to_em = sample_pos - surf.pos;
    let d = length(to_em);
    if (d < 0.05) {
        return out;
    }
    let l_dir = to_em / d;
    let ndl = max(dot(surf.normal, l_dir), 0.0);
    let cos_emit = max(dot(face_n, -l_dir), 0.0);
    if (ndl <= 0.0 || cos_emit < 0.02) {
        return out;
    }

    let origin = surf.pos + surf.normal * 0.02;
    let tmax = max(d - 0.15, 0.05);
    if (trace_occluded_skip(origin, l_dir, tmax, em.inst_id_pad.x)) {
        return out;
    }

    let pdf_nee = p_sel * (d * d) / max(cos_emit * vis_area, 1e-4);
    if (pdf_nee <= 1e-5) {
        return out;
    }

    let e_rgb = em.emissive_power.rgb;
    let ndv = max(dot(surf.normal, view_dir), 1e-4);
    let f0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
    let fres = fresnel_schlick(ndv, f0);
    let diff_col = surf.albedo * (1.0 - surf.metallic) * (vec3<f32>(1.0) - fres);
    let alpha = max(surf.roughness * surf.roughness, 0.0025);
    let pdf_diff = ndl / PI;
    let pdf_spec = pdf_ggx_vndf(surf.normal, view_dir, l_dir, alpha);

    if (allow_diff) {
        let mis_diff_pdf = select(pdf_diff, spec_prob * pdf_spec + (1.0 - spec_prob) * pdf_diff, use_combined_mis);
        let w_diff = power_heuristic(pdf_nee, mis_diff_pdf);
        out.diff = sanitize_vec3(diff_col * (1.0 / PI) * e_rgb * (ndl * w_diff / pdf_nee), 12.0);
    }
    if (allow_spec) {
        let mis_spec_pdf = select(pdf_spec, spec_prob * pdf_spec + (1.0 - spec_prob) * pdf_diff, use_combined_mis);
        let w_spec = power_heuristic(pdf_nee, mis_spec_pdf);
        let spec_brdf = eval_ggx_spec(surf.normal, view_dir, l_dir, f0, alpha);
        out.spec = sanitize_vec3(spec_brdf * e_rgb * (ndl * w_spec / pdf_nee), 12.0);
    }
    return out;
}

struct PathResult {
    rad: vec3<f32>,
    refl_gbuf: vec4<f32>,
    spec_hit_dist: f32,
}

fn trace_continuation_path(
    start_ro: vec3<f32>,
    start_rd: vec3<f32>,
    start_throughput: vec3<f32>,
    start_bsdf_pdf: f32,
    start_was_mirror: bool,
    start_roughness: f32,
    primary_hit_t: f32,
    max_bounces: u32,
    seed: ptr<function, u32>,
) -> PathResult {
    var ro = start_ro;
    var rd = start_rd;
    var throughput = start_throughput;
    var prev_bsdf_pdf = start_bsdf_pdf;
    var prev_was_mirror = start_was_mirror;
    var prev_roughness = start_roughness;
    var diffuse_depth = select(1u, 0u, start_was_mirror);
    let max_dist = max(u.pt_scalars.x, 4.0);
    var acc = vec3<f32>(0.0);
    var refl_gbuf = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    var spec_hit_dist = max_dist;

    for (var b = 1u; b <= 8u; b = b + 1u) {
        if (b > max_bounces) {
            break;
        }
        var rq: ray_query;
        rayQueryInitialize(
            &rq,
            tlas,
            RayDesc(0u, 0xFFu, 0.005, max_dist, ro, rd),
        );
        while (rayQueryProceed(&rq)) {
            let cand = rayQueryGetCandidateIntersection(&rq);
            if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE
                && candidate_alpha_pass(cand.instance_custom_data, cand.primitive_index, cand.barycentrics)) {
                rayQueryConfirmIntersection(&rq);
            }
        }
        let hit = rayQueryGetCommittedIntersection(&rq);
        let tri_hit = hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE;
        let ocean_enabled = (u.pt_extra.w & 1u) != 0u;
        let ocean_level = u.ambient_ground.w;
        var hit_ocean = false;
        var t_ocean = max_dist + 1.0;
        if (ocean_enabled && rd.y < -0.001 && ro.y > ocean_level) {
            let tc = (ocean_level - ro.y) / rd.y;
            if (tc > 0.01 && tc < max_dist && (!tri_hit || tc < hit.t)) {
                hit_ocean = true;
                t_ocean = tc;
            }
        }
        if (hit_ocean) {
            if (b == 1u) {
                spec_hit_dist = t_ocean;
            }
            let o_pos = ro + rd * t_ocean;
            let f_ocean = clamp(0.02 + 0.98 * pow(1.0 - max(-rd.y, 0.0), 5.0), 0.02, 0.96);
            let deep = vec3<f32>(0.012, 0.055, 0.125) * max(u.ambient_sky.w, 0.25);
            acc = acc + sanitize_vec3(throughput * deep * (1.0 - f_ocean), 6.0);
            throughput = throughput * max(f_ocean, 0.08);
            ro = o_pos + vec3<f32>(0.0, 0.02, 0.0);
            rd = normalize(vec3<f32>(rd.x, -rd.y, rd.z));
            prev_was_mirror = true;
            prev_bsdf_pdf = 1e6;
            continue;
        }
        if (!tri_hit) {
            let env_lod = select(
                select(prev_roughness * max(u.ibl_params.y, 0.0), max(u.ibl_params.y, 0.0), diffuse_depth >= 1u),
                0.0,
                prev_was_mirror,
            );
            let sky_cap = select(6.0, 16.0, diffuse_depth < 2u);
            acc = acc + sanitize_vec3(throughput * env_radiance(rd, env_lod), sky_cap);
            break;
        }

        if (b == 1u) {
            spec_hit_dist = hit.t;
        }

        let surf_raw = decode_hit(ro, rd, hit.t, hit.instance_custom_data, hit.primitive_index, hit.barycentrics);
        // Roughness regularization after diffuse hits prevents glossy secondary caustic fireflies.
        var surf = surf_raw;
        if (!prev_was_mirror) {
            surf.roughness = max(surf_raw.roughness, 0.25);
        }
        let max_em = max(surf.emissive.r, max(surf.emissive.g, surf.emissive.b));
        if (b == 1u && start_was_mirror && max_em <= 0.05) {
            refl_gbuf = vec4<f32>(oct_encode(surf_raw.normal), primary_hit_t + hit.t, surf_raw.roughness);
        }

        let is_direct_mirror_em = b == 1u && start_was_mirror && max_em > 0.01;
        let bounce_cap = select(
            select(6.0, 3.5, diffuse_depth >= 2u),
            16.0,
            is_direct_mirror_em,
        );

        if (max_em > 0.01) {
            var mis_w = 1.0;
            if (!prev_was_mirror && u.pt_extra.x != 0u) {
                let pdf_nee = emitter_nee_pdf_for_hit(ro, rd, hit.t, surf.normal, surf.inst_id);
                if (pdf_nee > 1e-5) {
                    mis_w = power_heuristic(prev_bsdf_pdf, pdf_nee);
                }
            }
            acc = acc + sanitize_vec3(throughput * surf.emissive * mis_w, bounce_cap);
        }

        let v = -rd;
        let eval_spec_direct = surf.roughness > MIRROR_ROUGHNESS;
        let shadow_mode = select(select(0u, 1u, b == 1u), 2u, b == 1u && start_was_mirror);
        let direct = eval_direct_lights_split(surf, v, eval_spec_direct, shadow_mode);
        let gi_boost = select(1.0, 1.60, diffuse_depth >= 1u);
        let non_em_cap = select(6.0, 4.5, diffuse_depth >= 2u);
        acc = acc + sanitize_vec3(throughput * (direct.diff + direct.spec) * gi_boost, non_em_cap);

        let ndv = max(dot(surf.normal, v), 1e-4);
        let f0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
        let fres = fresnel_schlick(ndv, f0);
        let f_max = max(fres.r, max(fres.g, fres.b));
        let is_mirror = surf.roughness <= MIRROR_ROUGHNESS;
        let spec_prob = clamp(
            mix(f_max, 0.90, surf.metallic) * select(1.0 - surf.roughness * 0.35, 1.0, is_mirror),
            0.15,
            0.85,
        );

        if (b == 1u) {
            let em_nee = eval_emissive_nee_split(
                surf,
                v,
                true,
                !is_mirror,
                true,
                spec_prob,
                seed,
            );
            acc = acc + sanitize_vec3(throughput * (em_nee.diff + em_nee.spec) * gi_boost, non_em_cap);
        }

        if (b == 1u && !prev_was_mirror && (u.pt_extra.w & 2u) != 0u) {
            let dist_open = clamp((hit.t - 0.15) / 1.85, 0.0, 1.0);
            let env_fill_lod = select(
                prev_roughness * max(u.ibl_params.y, 0.0),
                max(u.ibl_params.y, 0.0),
                diffuse_depth >= 1u,
            );
            let fill_w = select(0.40, 0.55, diffuse_depth >= 1u) * dist_open;
            acc = acc + sanitize_vec3(
                throughput * env_radiance(rd, env_fill_lod) * fill_w,
                non_em_cap,
            );
        }

        if (b == max_bounces) {
            let hemi_t = clamp(surf.normal.y * 0.5 + 0.5, 0.0, 1.0);
            let hemi_col = mix(
                max(u.ambient_ground.rgb, vec3<f32>(0.012, 0.016, 0.028)),
                max(u.ambient_sky.rgb, vec3<f32>(0.016, 0.024, 0.045)),
                hemi_t,
            );
            var tail_irr = hemi_col * max(u.ambient_sky.w, 0.14);
            if ((u.pt_extra.w & 2u) != 0u) {
                tail_irr = tail_irr + env_radiance(surf.normal, u.ibl_params.y) * 0.45;
            }
            let tail = surf.albedo * (1.0 - surf.metallic * 0.7) * tail_irr;
            acc = acc + sanitize_vec3(throughput * tail, non_em_cap);
            break;
        }

        // Russian Roulette begins at diffuse_depth >= 2 with a 0.25 survival floor to suppress 10x spikes.
        if (diffuse_depth >= 2u) {
            let rr_survive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.25, 0.95);
            if (rand01(seed) > rr_survive) {
                break;
            }
            throughput = throughput / rr_survive;
        }

        let alpha = max(surf.roughness * surf.roughness, 0.0025);
        let pick_spec = rand01(seed) < spec_prob;
        var next_dir = surf.normal;
        var next_pdf = 1.0;
        var next_is_mirror = false;

        if (pick_spec) {
            if (is_mirror) {
                next_dir = reflect(rd, surf.normal);
                if (dot(next_dir, surf.normal) <= 0.0) {
                    break;
                }
                throughput = throughput * clamp(fres / max(spec_prob, 0.15), vec3<f32>(0.0), vec3<f32>(2.5));
                next_pdf = 1e6;
                next_is_mirror = true;
            } else {
                let h = sample_ggx_vndf(surf.normal, v, alpha, rand01(seed), rand01(seed));
                next_dir = reflect(-v, h);
                let ndl = dot(surf.normal, next_dir);
                if (ndl <= 1e-4) {
                    break;
                }
                let vdh = max(dot(v, h), 0.0);
                let f_h = fresnel_schlick(vdh, f0);
                let lv = smith_lambda(ndv, alpha);
                let ll = smith_lambda(ndl, alpha);
                let g2_over_g1 = (1.0 + lv) / max(1.0 + lv + ll, 1e-5);
                let pdf_s = pdf_ggx_vndf(surf.normal, v, next_dir, alpha);
                let pdf_d = ndl / PI;
                next_pdf = spec_prob * pdf_s + (1.0 - spec_prob) * pdf_d;
                throughput = throughput * clamp(f_h * g2_over_g1 / max(spec_prob, 0.15), vec3<f32>(0.0), vec3<f32>(2.5));
            }
        } else {
            next_dir = cosine_hemisphere(surf.normal, rand01(seed), rand01(seed));
            let ndl = dot(surf.normal, next_dir);
            if (ndl <= 1e-4) {
                break;
            }
            let diff_tint = surf.albedo * (1.0 - surf.metallic) * (vec3<f32>(1.0) - fres);
            let pdf_s = pdf_ggx_vndf(surf.normal, v, next_dir, alpha);
            let pdf_d = ndl / PI;
            next_pdf = spec_prob * pdf_s + (1.0 - spec_prob) * pdf_d;
            throughput = throughput * clamp(diff_tint / max(1.0 - spec_prob, 0.15), vec3<f32>(0.0), vec3<f32>(2.0));
            diffuse_depth = diffuse_depth + 1u;
        }

        ro = surf.pos + surf.normal * 0.015;
        rd = next_dir;
        prev_bsdf_pdf = next_pdf;
        prev_was_mirror = next_is_mirror;
        prev_roughness = surf.roughness;

        if (max(throughput.r, max(throughput.g, throughput.b)) < 0.015) {
            break;
        }
    }
    return PathResult(sanitize_vec3(acc, 16.0), refl_gbuf, spec_hit_dist);
}

fn primary_ray(uv: vec2<f32>) -> array<vec3<f32>, 2> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let p_near_h = u.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let p_far_h = u.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let ro = p_near_h.xyz / select(1.0, p_near_h.w, abs(p_near_h.w) > 1e-6);
    let p_far = p_far_h.xyz / select(1.0, p_far_h.w, abs(p_far_h.w) > 1e-6);
    return array<vec3<f32>, 2>(ro, normalize(p_far - ro));
}

@compute @workgroup_size(8, 8, 1)
fn cs_pt_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = u.frame_dims.xy;
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let fdims = vec2<f32>(max(f32(dims.x), 1.0), max(f32(dims.y), 1.0));
    let center_uv = (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / fdims;
    let spp = clamp(u.frame_dims.z, 1u, 16u);
    let max_bounces = clamp(u.pt_params.x, 1u, 8u);
    let max_dist = max(u.pt_scalars.x, 4.0);
    let primary_max_dist = max(u.pt_scalars.z, max_dist);
    let frame_idx = u.frame_dims.w;

    let pix_hash = pcg_hash(gid.x * 1973u + gid.y * 9277u + 911u);
    var seed = pcg_hash(pix_hash ^ (frame_idx * 26699u));

    // Primary pixel-center ray gives razor-sharp G-buffer, albedo, motion vectors, and mirror reflections.
    let center_ray = primary_ray(center_uv);
    var rq0: ray_query;
    rayQueryInitialize(
        &rq0,
        tlas,
        RayDesc(0u, 0xFFu, 0.005, primary_max_dist, center_ray[0], center_ray[1]),
    );
    while (rayQueryProceed(&rq0)) {
        let cand = rayQueryGetCandidateIntersection(&rq0);
        if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE
            && candidate_alpha_pass(cand.instance_custom_data, cand.primitive_index, cand.barycentrics)) {
            rayQueryConfirmIntersection(&rq0);
        }
    }
    let hit0 = rayQueryGetCommittedIntersection(&rq0);

    if (hit0.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
        let raster_hdr = sanitize_vec3(textureLoad(t_hdr_src, coord, 0).rgb, 24.0);
        textureStore(out_albedo, coord, vec4<f32>(-1.0, -1.0, -1.0, -1.0));
        textureStore(out_gbuf, coord, vec4<f32>(0.0, 0.0, -1.0, 1.0));
        textureStore(out_diff_raw, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_spec_raw, coord, vec4<f32>(raster_hdr, 1.0));
        textureStore(out_motion, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        textureStore(out_reflected_gbuf, coord, vec4<f32>(0.0, 0.0, -1.0, 1.0));
        return;
    }

    let surf0 = decode_hit(
        center_ray[0],
        center_ray[1],
        hit0.t,
        hit0.instance_custom_data,
        hit0.primitive_index,
        hit0.barycentrics,
    );
    if (surf0.is_custom) {
        let raster_hdr = sanitize_vec3(textureLoad(t_hdr_src, coord, 0).rgb, 24.0);
        textureStore(out_albedo, coord, vec4<f32>(-1.0, -1.0, -1.0, -1.0));
        textureStore(out_gbuf, coord, vec4<f32>(0.0, 0.0, -1.0, 1.0));
        textureStore(out_diff_raw, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_spec_raw, coord, vec4<f32>(raster_hdr, 1.0));
        textureStore(out_motion, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        textureStore(out_reflected_gbuf, coord, vec4<f32>(0.0, 0.0, -1.0, 1.0));
        return;
    }
    let albedo_rgb = surf0.albedo * (1.0 - surf0.metallic * 0.85);
    let albedo_factor = max(albedo_rgb, vec3<f32>(0.005));
    let cam_dist = length(u.camera_pos.xyz - surf0.pos);

    let prev_clip = u.prev_view_proj * vec4<f32>(surf0.pos, 1.0);
    var motion = vec2<f32>(0.0);
    if (prev_clip.w > 1e-5) {
        let prev_ndc = prev_clip.xy / prev_clip.w;
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        motion = center_uv - prev_uv;
    }

    let is_mirror0 = surf0.roughness <= MIRROR_ROUGHNESS;
    let primary_em = surf0.emissive;
    let is_prim_em = max(primary_em.r, max(primary_em.g, primary_em.b)) > 0.05;

    textureStore(out_albedo, coord, vec4<f32>(albedo_rgb, surf0.metallic));
    textureStore(out_gbuf, coord, vec4<f32>(oct_encode(surf0.normal), cam_dist, surf0.roughness));

    // Stratified jitter grid dimensions.
    let grid_x = u32(ceil(sqrt(f32(spp))));
    let grid_y = max((spp + grid_x - 1u) / grid_x, 1u);

    let direct0 = eval_direct_lights_split(surf0, -center_ray[1], !is_mirror0, 2u);

    var diff_sum = vec3<f32>(0.0);
    var spec_sum = vec3<f32>(0.0);
    var refl_gbuf_out = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    var spec_hit_sum = 0.0;
    var spec_hit_cnt = 0.0;

    for (var s = 0u; s < 16u; s = s + 1u) {
        if (s >= spp) {
            break;
        }
        var surf = surf0;
        var rd = center_ray[1];
        var reuse_direct0 = true;
        if (!is_mirror0 && s > 0u) {
            let sx = f32(s % grid_x);
            let sy = f32(s / grid_x);
            let jx = (sx + rand01(&seed)) / f32(grid_x) - 0.5;
            let jy = (sy + rand01(&seed)) / f32(grid_y) - 0.5;
            let uv_s = clamp(center_uv + vec2<f32>(jx, jy) * (0.75 / fdims), vec2<f32>(0.0), vec2<f32>(1.0));
            let r_s = primary_ray(uv_s);
            var rq_s: ray_query;
            rayQueryInitialize(
                &rq_s,
                tlas,
                RayDesc(0u, 0xFFu, 0.005, primary_max_dist, r_s[0], r_s[1]),
            );
            while (rayQueryProceed(&rq_s)) {
                let cand = rayQueryGetCandidateIntersection(&rq_s);
                if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE
                    && candidate_alpha_pass(cand.instance_custom_data, cand.primitive_index, cand.barycentrics)) {
                    rayQueryConfirmIntersection(&rq_s);
                }
            }
            let hit_s = rayQueryGetCommittedIntersection(&rq_s);
            if (hit_s.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
                let cand = decode_hit(r_s[0], r_s[1], hit_s.t, hit_s.instance_custom_data, hit_s.primitive_index, hit_s.barycentrics);
                if (dot(cand.normal, surf0.normal) > 0.85 && abs(cand.t - surf0.t) / max(surf0.t, 0.1) < 0.08) {
                    reuse_direct0 = cand.inst_id == surf0.inst_id
                        && dot(cand.normal, surf0.normal) > 0.94
                        && abs(cand.t - surf0.t) < 0.03;
                    surf = cand;
                    rd = r_s[1];
                }
            }
        }

        let v = -rd;
        let ndv = max(dot(surf.normal, v), 1e-4);
        let f0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
        let fres = fresnel_schlick(ndv, f0);
        let diff_tint = surf.albedo * (1.0 - surf.metallic) * (vec3<f32>(1.0) - fres);
        let origin = surf.pos + surf.normal * 0.015;
        let is_mirror = surf.roughness <= MIRROR_ROUGHNESS;
        let alpha = max(surf.roughness * surf.roughness, 0.0025);
        let sample_seq = frame_idx * spp + s;

        // 1. Direct analytic lights (split diffuse & specular; reuse pixel-center visibility when subpixel stays coplanar).
        var direct = direct0;
        if (!reuse_direct0) {
            direct = eval_direct_lights_split(surf, v, !is_mirror, 2u);
        }
        var s_diff = direct.diff;
        var s_spec = primary_em + direct.spec;

        if ((u.pt_extra.w & 2u) != 0u) {
            let hemi = surf.normal.y * 0.5 + 0.5;
            let amb_col = u.ambient_ground.rgb * max(u.ambient_sky.w, 0.0) * mix(0.45, 1.15, hemi);
            s_diff = s_diff + amb_col * diff_tint * 0.35;
        }

        // 2. Explicit Emissive Area-Light NEE (with per-lobe MIS power heuristic).
        let em_nee = eval_emissive_nee_split(
            surf,
            v,
            max(diff_tint.r, max(diff_tint.g, diff_tint.b)) > 0.005,
            !is_mirror && max(fres.r, max(fres.g, fres.b)) > 0.005,
            false,
            0.0,
            &seed,
        );
        s_diff = s_diff + em_nee.diff;
        s_spec = s_spec + em_nee.spec;

        // 3. Dedicated diffuse continuation branch with Cranley-Patterson R2 primary sampling.
        if (max(diff_tint.r, max(diff_tint.g, diff_tint.b)) > 0.005) {
            let d_u = r2_sample(pix_hash, sample_seq);
            let d_dir = cosine_hemisphere(surf.normal, d_u.x, d_u.y);
            let d_ndl = max(dot(surf.normal, d_dir), 0.0);
            if (d_ndl > 1e-4) {
                let d_pdf = d_ndl / PI;
                let d_res = trace_continuation_path(origin, d_dir, diff_tint, d_pdf, false, surf.roughness, surf.t, max_bounces, &seed);
                s_diff = s_diff + d_res.rad;
            }
        }

        // 4. Dedicated specular continuation branch (exact mirror ray for roughness <= 0.10, R2 GGX VNDF otherwise).
        if (max(fres.r, max(fres.g, fres.b)) > 0.005) {
            if (is_mirror) {
                let m_dir = reflect(rd, surf.normal);
                if (dot(m_dir, surf.normal) > 0.0) {
                    let m_res = trace_continuation_path(origin, m_dir, fres, 1e6, true, 0.0, surf.t, max_bounces, &seed);
                    s_spec = s_spec + m_res.rad;
                    if (s == 0u) {
                        refl_gbuf_out = m_res.refl_gbuf;
                    }
                    spec_hit_sum = spec_hit_sum + m_res.spec_hit_dist;
                    spec_hit_cnt = spec_hit_cnt + 1.0;
                }
            } else {
                let s_u = r2_sample(pix_hash ^ 0x9E3779B9u, sample_seq);
                let h = sample_ggx_vndf(surf.normal, v, alpha, s_u.x, s_u.y);
                let l_dir = reflect(-v, h);
                let l_ndl = dot(surf.normal, l_dir);
                if (l_ndl > 1e-4) {
                    let vdh = max(dot(v, h), 0.0);
                    let f_h = fresnel_schlick(vdh, f0);
                    let lv = smith_lambda(ndv, alpha);
                    let ll = smith_lambda(l_ndl, alpha);
                    let g2_over_g1 = (1.0 + lv) / max(1.0 + lv + ll, 1e-5);
                    let ms_boost = 1.0 + surf.roughness * (0.35 + 0.35 * surf.metallic);
                    let spec_weight = min(f_h * g2_over_g1 * ms_boost, vec3<f32>(2.5));
                    let pdf_s = pdf_ggx_vndf(surf.normal, v, l_dir, alpha);
                    let spec_bounces = select(
                        max_bounces,
                        1u,
                        surf.roughness > 0.45 && max(fres.r, max(fres.g, fres.b)) < 0.12,
                    );
                    let s_res = trace_continuation_path(origin, l_dir, spec_weight, pdf_s, false, surf.roughness, surf.t, spec_bounces, &seed);
                    s_spec = s_spec + s_res.rad;
                    spec_hit_sum = spec_hit_sum + s_res.spec_hit_dist;
                    spec_hit_cnt = spec_hit_cnt + 1.0;
                }
            }
        }

        // Demodulate diffuse by albedo_factor and firefly-clamp indirect/sample illumination.
        let demod_diff = sanitize_vec3(s_diff / albedo_factor, 16.0);
        let prim_cap = select(12.0, 16.0, is_prim_em || (is_mirror0 && refl_gbuf_out.z < 0.0));
        let clean_spec = sanitize_vec3(s_spec, prim_cap);
        diff_sum = diff_sum + demod_diff;
        spec_sum = spec_sum + clean_spec;
    }

    let inv_spp = 1.0 / f32(spp);
    let avg_spec_hit = select(0.0, clamp(spec_hit_sum / spec_hit_cnt, 0.0, 65000.0), spec_hit_cnt > 0.0);
    textureStore(out_motion, coord, vec4<f32>(motion, avg_spec_hit, select(0.0, 1.0, is_prim_em)));
    textureStore(out_reflected_gbuf, coord, refl_gbuf_out);
    textureStore(out_diff_raw, coord, vec4<f32>(diff_sum * inv_spp, 1.0));
    textureStore(out_spec_raw, coord, vec4<f32>(spec_sum * inv_spp, 1.0));
}
"#;

const SVGF_TEMPORAL_WGSL: &str = r#"
struct TemporalUniforms {
    dims_flags: vec4<u32>, // [width, height, reset_history, svgf_enabled]
    params: vec4<f32>,     // [alpha_min_moving, normal_thresh, depth_thresh, rough_thresh]
}

@group(0) @binding(0) var<uniform> u: TemporalUniforms;

@group(1) @binding(0) var t_gbuf: texture_2d<f32>;
@group(1) @binding(1) var t_prev_gbuf: texture_2d<f32>;
@group(1) @binding(2) var t_albedo: texture_2d<f32>;
@group(1) @binding(3) var t_motion: texture_2d<f32>;
@group(1) @binding(4) var t_diff_raw: texture_2d<f32>;
@group(1) @binding(5) var t_spec_raw: texture_2d<f32>;
@group(1) @binding(6) var t_diff_hist_prev: texture_2d<f32>;
@group(1) @binding(7) var t_spec_hist_prev: texture_2d<f32>;
@group(1) @binding(8) var t_moments_hist_prev: texture_2d<f32>;
@group(1) @binding(9) var out_diff_hist: texture_storage_2d<rgba32float, write>;
@group(1) @binding(10) var out_spec_hist: texture_storage_2d<rgba32float, write>;
@group(1) @binding(11) var out_moments_hist: texture_storage_2d<rgba32float, write>;
@group(1) @binding(12) var t_refl_gbuf: texture_2d<f32>;
@group(1) @binding(13) var t_prev_refl_gbuf: texture_2d<f32>;

const MIRROR_ROUGHNESS: f32 = 0.10;

fn sanitize(c: vec3<f32>) -> vec3<f32> {
    let ok = (c.x == c.x) && (c.y == c.y) && (c.z == c.z);
    return clamp(select(vec3<f32>(0.0), c, ok), vec3<f32>(0.0), vec3<f32>(32.0));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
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

fn tap_valid(curr_n: vec3<f32>, curr_z: f32, curr_rough: f32, prev_g: vec4<f32>) -> bool {
    if (prev_g.z < 0.0) {
        return false;
    }
    let prev_n = oct_decode(prev_g.xy);
    let n_ok = dot(curr_n, prev_n) > u.params.y;
    let z_ok = abs(curr_z - prev_g.z) / max(curr_z, 0.05) < u.params.z;
    let r_ok = abs(curr_rough - prev_g.w) < u.params.w;
    return n_ok && z_ok && r_ok;
}

fn refl_valid(curr_refl: vec4<f32>, prev_refl: vec4<f32>) -> bool {
    if (curr_refl.z <= 0.0) {
        return prev_refl.z <= 0.0;
    }
    if (prev_refl.z <= 0.0) {
        return false;
    }
    let rn_c = oct_decode(curr_refl.xy);
    let rn_p = oct_decode(prev_refl.xy);
    return dot(rn_c, rn_p) > 0.85
        && abs(curr_refl.z - prev_refl.z) / max(curr_refl.z, 0.1) < 0.12;
}

@compute @workgroup_size(8, 8, 1)
fn cs_svgf_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = u.dims_flags.xy;
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let dim_i = vec2<i32>(i32(dims.x), i32(dims.y));
    let fdims = vec2<f32>(max(f32(dims.x), 1.0), max(f32(dims.y), 1.0));

    var curr_diff = sanitize(textureLoad(t_diff_raw, coord, 0).rgb);
    var curr_spec = sanitize(textureLoad(t_spec_raw, coord, 0).rgb);
    let curr_g = textureLoad(t_gbuf, coord, 0);
    let curr_refl = textureLoad(t_refl_gbuf, coord, 0);
    let curr_alb = textureLoad(t_albedo, coord, 0);

    // Sky pixels pass straight through without temporal blending or variance.
    if (curr_g.z < 0.0 || curr_alb.a < 0.0) {
        textureStore(out_diff_hist, coord, vec4<f32>(curr_diff, 1.0));
        textureStore(out_spec_hist, coord, vec4<f32>(curr_spec, 1.0));
        textureStore(out_moments_hist, coord, vec4<f32>(luma(curr_spec), luma(curr_spec) * luma(curr_spec), 1.0, 0.0));
        return;
    }

    let curr_n = oct_decode(curr_g.xy);
    let curr_z = curr_g.z;
    let curr_rough = curr_g.w;
    let is_mirror = curr_rough <= MIRROR_ROUGHNESS;
    let motion_raw = textureLoad(t_motion, coord, 0);
    let motion = motion_raw.xy;
    let is_prim_em = motion_raw.w > 0.5;
    let motion_len = length(motion);
    let uv = (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / fdims;
    let prev_uv = uv - motion;
    let reset_history = u.dims_flags.z != 0u;
    let svgf_enabled = u.dims_flags.w != 0u;

    // Pre-temporal 3x3 surface-consistent firefly clamp prevents single-sample spikes from burning into 1/N history.
    if (!is_prim_em) {
        var nbr_d_max = vec3<f32>(0.0);
        var nbr_d_sum = vec3<f32>(0.0);
        var nbr_s_max = vec3<f32>(0.0);
        var nbr_s_sum = vec3<f32>(0.0);
        var nbr_cnt = 0.0;
        let rn_c = select(vec3<f32>(0.0, 1.0, 0.0), oct_decode(curr_refl.xy), is_mirror && curr_refl.z > 0.0);
        for (var oy = -1; oy <= 1; oy = oy + 1) {
            for (var ox = -1; ox <= 1; ox = ox + 1) {
                if (ox == 0 && oy == 0) {
                    continue;
                }
                let sc = clamp(coord + vec2<i32>(ox, oy), vec2<i32>(0), dim_i - vec2<i32>(1));
                let sg = textureLoad(t_gbuf, sc, 0);
                if (sg.z < 0.0) {
                    continue;
                }
                let sn = oct_decode(sg.xy);
                if (dot(curr_n, sn) < 0.80 || abs(curr_z - sg.z) / max(curr_z, 0.05) > 0.12 || abs(curr_rough - sg.w) > 0.15) {
                    continue;
                }
                if (is_mirror) {
                    if (curr_refl.z <= 0.0) {
                        continue;
                    }
                    let sr = textureLoad(t_refl_gbuf, sc, 0);
                    if (sr.z <= 0.0) {
                        continue;
                    }
                    let rn_s = oct_decode(sr.xy);
                    if (dot(rn_c, rn_s) < 0.85 || abs(curr_refl.z - sr.z) / max(curr_refl.z, 0.1) > 0.12) {
                        continue;
                    }
                }
                let sd = sanitize(textureLoad(t_diff_raw, sc, 0).rgb);
                let ss = sanitize(textureLoad(t_spec_raw, sc, 0).rgb);
                nbr_d_max = max(nbr_d_max, sd);
                nbr_d_sum = nbr_d_sum + sd;
                nbr_s_max = max(nbr_s_max, ss);
                nbr_s_sum = nbr_s_sum + ss;
                nbr_cnt = nbr_cnt + 1.0;
            }
        }
        if (nbr_cnt >= 3.0) {
            let inv_nbr = 1.0 / nbr_cnt;
            let d_cap = max(nbr_d_max * 2.0, nbr_d_sum * inv_nbr * 3.5 + vec3<f32>(0.35));
            let s_cap = max(nbr_s_max * 2.0, nbr_s_sum * inv_nbr * 3.5 + vec3<f32>(0.35));
            curr_diff = min(curr_diff, d_cap);
            if (!is_mirror || curr_refl.z > 0.0) {
                curr_spec = min(curr_spec, s_cap);
            }
        }
    }

    var hist_valid = false;
    var refl_hist_ok = false;
    var prev_diff = vec3<f32>(0.0);
    var prev_spec = vec3<f32>(0.0);
    var prev_mom = vec4<f32>(0.0);

    if (!reset_history && prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0) {
        if (motion_len < 1e-4) {
            let pg = textureLoad(t_prev_gbuf, coord, 0);
            if (tap_valid(curr_n, curr_z, curr_rough, pg)) {
                hist_valid = true;
                refl_hist_ok = !is_mirror || refl_valid(curr_refl, textureLoad(t_prev_refl_gbuf, coord, 0));
                prev_diff = sanitize(textureLoad(t_diff_hist_prev, coord, 0).rgb);
                prev_spec = sanitize(textureLoad(t_spec_hist_prev, coord, 0).rgb);
                prev_mom = textureLoad(t_moments_hist_prev, coord, 0);
            }
        } else {
            // Manual geometry-validated bilinear reprojection (no linear sampler on Rgba32Float).
            let pf = prev_uv * fdims - vec2<f32>(0.5);
            let base = vec2<i32>(floor(pf));
            let frac = clamp(pf - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
            let bw = array<f32, 4>(
                (1.0 - frac.x) * (1.0 - frac.y),
                frac.x * (1.0 - frac.y),
                (1.0 - frac.x) * frac.y,
                frac.x * frac.y,
            );
            let offsets = array<vec2<i32>, 4>(
                vec2<i32>(0, 0),
                vec2<i32>(1, 0),
                vec2<i32>(0, 1),
                vec2<i32>(1, 1),
            );
            var wsum = 0.0;
            var spec_wsum = 0.0;
            for (var i = 0u; i < 4u; i = i + 1u) {
                let sc = base + offsets[i];
                if (sc.x < 0 || sc.y < 0 || sc.x >= dim_i.x || sc.y >= dim_i.y) {
                    continue;
                }
                let pg = textureLoad(t_prev_gbuf, sc, 0);
                if (!tap_valid(curr_n, curr_z, curr_rough, pg)) {
                    continue;
                }
                let w = bw[i];
                prev_diff = prev_diff + sanitize(textureLoad(t_diff_hist_prev, sc, 0).rgb) * w;
                prev_mom = prev_mom + textureLoad(t_moments_hist_prev, sc, 0) * w;
                wsum = wsum + w;
                if (!is_mirror || refl_valid(curr_refl, textureLoad(t_prev_refl_gbuf, sc, 0))) {
                    prev_spec = prev_spec + sanitize(textureLoad(t_spec_hist_prev, sc, 0).rgb) * w;
                    spec_wsum = spec_wsum + w;
                }
            }
            if (wsum > 1e-4) {
                let inv_w = 1.0 / wsum;
                prev_diff = prev_diff * inv_w;
                prev_mom = prev_mom * inv_w;
                hist_valid = true;
                if (spec_wsum > 1e-4) {
                    prev_spec = prev_spec * (1.0 / spec_wsum);
                    refl_hist_ok = true;
                }
            }
        }
    }

    let curr_l = luma(curr_diff);
    let curr_l2 = curr_l * curr_l;
    var out_diff = curr_diff;
    var out_spec = curr_spec;
    var m1 = curr_l;
    var m2 = curr_l2;
    var hist_len = 1.0;

    if (hist_valid) {
        hist_len = min(max(prev_mom.z, 0.0) + 1.0, 256.0);
        if (motion_len < 1e-4) {
            let alpha = 1.0 / hist_len;
            out_diff = mix(prev_diff, curr_diff, alpha);
            out_spec = select(curr_spec, mix(prev_spec, curr_spec, alpha), refl_hist_ok);
            m1 = mix(prev_mom.x, curr_l, alpha);
            m2 = mix(prev_mom.y, curr_l2, alpha);
        } else {
            // 3x3 neighborhood variance clamp prevents ghosting during camera/object motion.
            var d_mean = vec3<f32>(0.0);
            var d_m2 = vec3<f32>(0.0);
            var s_mean = vec3<f32>(0.0);
            var s_m2 = vec3<f32>(0.0);
            var n_cnt = 0.0;
            for (var oy = -1; oy <= 1; oy = oy + 1) {
                for (var ox = -1; ox <= 1; ox = ox + 1) {
                    let sc = clamp(coord + vec2<i32>(ox, oy), vec2<i32>(0), dim_i - vec2<i32>(1));
                    let sg = textureLoad(t_gbuf, sc, 0);
                    if (sg.z < 0.0) {
                        continue;
                    }
                    let sn = oct_decode(sg.xy);
                    if (dot(curr_n, sn) < 0.75 || abs(curr_z - sg.z) / max(curr_z, 0.05) > 0.12) {
                        continue;
                    }
                    let sd = sanitize(textureLoad(t_diff_raw, sc, 0).rgb);
                    let ss = sanitize(textureLoad(t_spec_raw, sc, 0).rgb);
                    d_mean = d_mean + sd;
                    d_m2 = d_m2 + sd * sd;
                    s_mean = s_mean + ss;
                    s_m2 = s_m2 + ss * ss;
                    n_cnt = n_cnt + 1.0;
                }
            }
            let inv_n = 1.0 / max(n_cnt, 1.0);
            d_mean = d_mean * inv_n;
            s_mean = s_mean * inv_n;
            let d_std = sqrt(max(d_m2 * inv_n - d_mean * d_mean, vec3<f32>(0.0)));
            let s_std = sqrt(max(s_m2 * inv_n - s_mean * s_mean, vec3<f32>(0.0)));
            let clamped_prev_d = clamp(prev_diff, d_mean - d_std * 2.0, d_mean + d_std * 2.0);
            let clamped_prev_s = clamp(prev_spec, s_mean - s_std * 2.0, s_mean + s_std * 2.0);
            let alpha = max(1.0 / hist_len, u.params.x);
            out_diff = mix(clamped_prev_d, curr_diff, alpha);
            // Keep bright emissive/sky mirror reflections razor-sharp; gently blend validated non-emissive mirror hits.
            if (is_mirror) {
                if (curr_refl.z > 0.0 && refl_hist_ok) {
                    out_spec = mix(clamped_prev_s, curr_spec, 0.45);
                } else {
                    out_spec = curr_spec;
                }
            } else {
                out_spec = mix(clamped_prev_s, curr_spec, alpha);
            }
            m1 = mix(prev_mom.x, curr_l, alpha);
            m2 = mix(prev_mom.y, curr_l2, alpha);
        }
    }

    var variance = max(m2 - m1 * m1, 0.0);
    // Bootstrap variance spatially on frame 1 or newly disoccluded pixels for strong SVGF denoising.
    if (svgf_enabled && hist_len < 4.0) {
        var sp_m1 = 0.0;
        var sp_m2 = 0.0;
        var sp_cnt = 0.0;
        for (var oy = -1; oy <= 1; oy = oy + 1) {
            for (var ox = -1; ox <= 1; ox = ox + 1) {
                let sc = clamp(coord + vec2<i32>(ox, oy), vec2<i32>(0), dim_i - vec2<i32>(1));
                let sg = textureLoad(t_gbuf, sc, 0);
                if (sg.z < 0.0) {
                    continue;
                }
                let sn = oct_decode(sg.xy);
                if (dot(curr_n, sn) < 0.70 || abs(curr_z - sg.z) / max(curr_z, 0.05) > 0.12) {
                    continue;
                }
                let sl = luma(sanitize(textureLoad(t_diff_raw, sc, 0).rgb));
                sp_m1 = sp_m1 + sl;
                sp_m2 = sp_m2 + sl * sl;
                sp_cnt = sp_cnt + 1.0;
            }
        }
        if (sp_cnt > 1.0) {
            let inv_c = 1.0 / sp_cnt;
            let sm1 = sp_m1 * inv_c;
            let sm2 = sp_m2 * inv_c;
            variance = max(sm2 - sm1 * sm1, 0.0);
        }
    }

    textureStore(out_diff_hist, coord, vec4<f32>(sanitize(out_diff), 1.0));
    textureStore(out_spec_hist, coord, vec4<f32>(sanitize(out_spec), 1.0));
    textureStore(out_moments_hist, coord, vec4<f32>(m1, m2, hist_len, variance));
}
"#;

const SVGF_ATROUS_WGSL: &str = r#"
struct AtrousUniforms {
    dims_step: vec4<u32>, // [width, height, step, pass_idx]
    params: vec4<f32>,    // [phi_normal, phi_depth, phi_luma_start, phi_luma_end]
}

@group(0) @binding(0) var<uniform> u: AtrousUniforms;

@group(1) @binding(0) var t_diff_in: texture_2d<f32>;
@group(1) @binding(1) var t_spec_in: texture_2d<f32>;
@group(1) @binding(2) var t_moments: texture_2d<f32>;
@group(1) @binding(3) var t_gbuf: texture_2d<f32>;
@group(1) @binding(4) var out_diff: texture_storage_2d<rgba32float, write>;
@group(1) @binding(5) var out_spec: texture_storage_2d<rgba32float, write>;
@group(1) @binding(6) var t_refl_gbuf: texture_2d<f32>;

const MIRROR_ROUGHNESS: f32 = 0.10;

fn sanitize(c: vec3<f32>) -> vec3<f32> {
    let ok = (c.x == c.x) && (c.y == c.y) && (c.z == c.z);
    return clamp(select(vec3<f32>(0.0), c, ok), vec3<f32>(0.0), vec3<f32>(32.0));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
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

fn b3_weight(offset: i32) -> f32 {
    let a = abs(offset);
    if (a == 0) {
        return 0.375; // 6/16
    } else if (a == 1) {
        return 0.25; // 4/16
    }
    return 0.0625; // 1/16
}

fn filtered_variance(coord: vec2<i32>, dim_i: vec2<i32>) -> f32 {
    var sum = 0.0;
    var wsum = 0.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        let wy = select(0.25, 0.5, oy == 0);
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let wx = select(0.25, 0.5, ox == 0);
            let sc = clamp(coord + vec2<i32>(ox, oy), vec2<i32>(0), dim_i - vec2<i32>(1));
            let w = wx * wy;
            sum = sum + max(textureLoad(t_moments, sc, 0).w, 0.0) * w;
            wsum = wsum + w;
        }
    }
    return sum / max(wsum, 1e-4);
}

@compute @workgroup_size(8, 8, 1)
fn cs_svgf_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = u.dims_step.xy;
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let dim_i = vec2<i32>(i32(dims.x), i32(dims.y));
    let step_i = i32(max(u.dims_step.z, 1u));
    let step_f = f32(step_i);

    let diff_c = sanitize(textureLoad(t_diff_in, coord, 0).rgb);
    let spec_c = sanitize(textureLoad(t_spec_in, coord, 0).rgb);
    let g_c = textureLoad(t_gbuf, coord, 0);
    let refl_c = textureLoad(t_refl_gbuf, coord, 0);

    if (g_c.z < 0.0) {
        textureStore(out_diff, coord, vec4<f32>(diff_c, 1.0));
        textureStore(out_spec, coord, vec4<f32>(spec_c, 1.0));
        return;
    }

    let n_c = oct_decode(g_c.xy);
    let z_c = g_c.z;
    let rough_c = clamp(g_c.w, 0.04, 1.0);
    let is_mirror_c = rough_c <= MIRROR_ROUGHNESS;
    let has_refl_geom = is_mirror_c && refl_c.z > 0.0;
    let rn_c = select(vec3<f32>(0.0, 1.0, 0.0), oct_decode(refl_c.xy), has_refl_geom);
    let mom_c = textureLoad(t_moments, coord, 0);
    let hist_len = max(mom_c.z, 1.0);
    let conv_t = clamp((hist_len - 1.0) / 24.0, 0.0, 1.0);
    let var_c = filtered_variance(coord, dim_i);
    let std_l = sqrt(max(var_c, 0.0));
    let luma_c = luma(diff_c);
    let spec_luma_c = luma(spec_c);

    // Taper phi_luma cleanly as history accumulates: strong smooth denoise on frame 1/motion, crisp detail when converged.
    let phi_l = mix(u.params.z, u.params.w, conv_t);
    let phi_n = u.params.x;
    let depth_denom = max(z_c * u.params.y, 0.04) * step_f;
    let diff_l_denom = phi_l * std_l + 0.025;

    let filter_spec = rough_c > MIRROR_ROUGHNESS
        && (step_i <= 2 || (rough_c > 0.20 && step_i <= 4) || rough_c > 0.28);
    let filter_mirror_refl = has_refl_geom && step_i <= 4;
    let gloss_t = clamp((rough_c - MIRROR_ROUGHNESS) / 0.18, 0.0, 1.0);
    let rough_t = clamp((rough_c - MIRROR_ROUGHNESS) / 0.45, 0.0, 1.0);
    let spec_phi_n = mix(96.0, 12.0, rough_t);
    let spec_r_sigma = mix(0.05, 0.20, rough_t);
    let spec_l_denom = mix(0.65, 3.5, gloss_t * rough_t) * max(spec_luma_c * 0.25, 0.14) + 0.04;
    let mirror_z_denom = max(refl_c.z * 0.03 * step_f, 0.04);
    let mirror_l_denom = mix(1.8, 0.75, conv_t) * max(spec_luma_c * 0.35, 0.22) + 0.06;

    // Soft neighborhood firefly clamp for rough specular lobes.
    var spec_clamp_max = 32.0;
    if (filter_spec && rough_c > 0.22) {
        var sl_acc = 0.0;
        var sl_cnt = 0.0;
        for (var fy = -1; fy <= 1; fy = fy + 1) {
            for (var fx = -1; fx <= 1; fx = fx + 1) {
                let fc = clamp(coord + vec2<i32>(fx, fy), vec2<i32>(0), dim_i - vec2<i32>(1));
                sl_acc = sl_acc + luma(sanitize(textureLoad(t_spec_in, fc, 0).rgb));
                sl_cnt = sl_cnt + 1.0;
            }
        }
        spec_clamp_max = max((sl_acc / max(sl_cnt, 1.0)) * 3.5, 2.5);
    }

    var diff_sum = vec3<f32>(0.0);
    var diff_wsum = 0.0;
    var spec_sum = vec3<f32>(0.0);
    var spec_wsum = 0.0;

    for (var oy = -2; oy <= 2; oy = oy + 1) {
        let ky = b3_weight(oy);
        for (var ox = -2; ox <= 2; ox = ox + 1) {
            let k = ky * b3_weight(ox);
            let sc = clamp(coord + vec2<i32>(ox * step_i, oy * step_i), vec2<i32>(0), dim_i - vec2<i32>(1));
            let g_q = textureLoad(t_gbuf, sc, 0);
            if (g_q.z < 0.0) {
                continue;
            }
            let n_q = oct_decode(g_q.xy);
            let ndot = max(dot(n_c, n_q), 0.0);
            let w_n = pow(ndot, phi_n);
            let w_z = exp(-abs(z_c - g_q.z) / depth_denom);

            let diff_q = sanitize(textureLoad(t_diff_in, sc, 0).rgb);
            let w_l = exp(-abs(luma_c - luma(diff_q)) / diff_l_denom);
            let w_d = k * w_n * w_z * w_l;
            diff_sum = diff_sum + diff_q * w_d;
            diff_wsum = diff_wsum + w_d;

            if (filter_spec) {
                var spec_q = sanitize(textureLoad(t_spec_in, sc, 0).rgb);
                let sq_l = luma(spec_q);
                if (sq_l > spec_clamp_max) {
                    spec_q = spec_q * (spec_clamp_max / max(sq_l, 1e-4));
                }
                let w_r = exp(-abs(rough_c - clamp(g_q.w, 0.04, 1.0)) / spec_r_sigma);
                let w_sl = exp(-abs(spec_luma_c - luma(spec_q)) / spec_l_denom);
                let w_s = k * pow(ndot, spec_phi_n) * w_z * w_r * w_sl;
                spec_sum = spec_sum + spec_q * w_s;
                spec_wsum = spec_wsum + w_s;
            } else if (filter_mirror_refl && g_q.w <= MIRROR_ROUGHNESS) {
                // Filter non-emissive objects reflected inside mirrors while keeping sky & bright neon untouched.
                let refl_q = textureLoad(t_refl_gbuf, sc, 0);
                if (refl_q.z > 0.0) {
                    let rn_q = oct_decode(refl_q.xy);
                    let w_rn = pow(max(dot(rn_c, rn_q), 0.0), 32.0);
                    let w_rz = exp(-abs(refl_c.z - refl_q.z) / mirror_z_denom);
                    let w_rr = exp(-abs(refl_c.w - refl_q.w) / 0.10);
                    let spec_q = sanitize(textureLoad(t_spec_in, sc, 0).rgb);
                    let w_sl = exp(-abs(spec_luma_c - luma(spec_q)) / mirror_l_denom);
                    let w_ms = k * pow(ndot, 48.0) * w_z * w_rn * w_rz * w_rr * w_sl;
                    spec_sum = spec_sum + spec_q * w_ms;
                    spec_wsum = spec_wsum + w_ms;
                }
            }
        }
    }

    let out_d = select(diff_c, diff_sum / max(diff_wsum, 1e-5), diff_wsum > 1e-5);
    // Bright emissive neon bars and sky in mirrors (refl_c.z < 0.0) remain 100% untouched.
    let out_s = select(
        spec_c,
        spec_sum / max(spec_wsum, 1e-5),
        (filter_spec || filter_mirror_refl) && spec_wsum > 1e-5,
    );
    textureStore(out_diff, coord, vec4<f32>(sanitize(out_d), 1.0));
    textureStore(out_spec, coord, vec4<f32>(sanitize(out_s), 1.0));
}
"#;

const SVGF_MODULATE_WGSL: &str = r#"
struct ModulateUniforms {
    dims: vec4<u32>,
    fog_color_density: vec4<f32>,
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

@group(0) @binding(0) var<uniform> u: ModulateUniforms;

@group(1) @binding(0) var t_diff: texture_2d<f32>;
@group(1) @binding(1) var t_spec: texture_2d<f32>;
@group(1) @binding(2) var t_albedo: texture_2d<f32>;
@group(1) @binding(3) var t_gbuf: texture_2d<f32>;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let ok = (c.x == c.x) && (c.y == c.y) && (c.z == c.z);
    return clamp(select(vec3<f32>(0.0), c, ok), vec3<f32>(0.0), vec3<f32>(32.0));
}

@fragment
fn fs_svgf_modulate(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dim_i = vec2<i32>(max(i32(u.dims.x), 1), max(i32(u.dims.y), 1));
    let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), dim_i - vec2<i32>(1));
    let alb = textureLoad(t_albedo, coord, 0);
    let g = textureLoad(t_gbuf, coord, 0);
    let spec = sanitize_hdr(textureLoad(t_spec, coord, 0).rgb);

    if (alb.a < 0.0 || g.z < 0.0) {
        return vec4<f32>(spec, 1.0);
    }

    let diff = sanitize_hdr(textureLoad(t_diff, coord, 0).rgb);
    var hdr = diff * max(alb.rgb, vec3<f32>(0.0)) + spec;
    let fog_density = u.fog_color_density.w;
    if (fog_density > 0.0) {
        let fog_factor = 1.0 - exp(-fog_density * max(g.z, 0.0));
        hdr = mix(hdr, u.fog_color_density.rgb, clamp(fog_factor, 0.0, 1.0));
    }
    return vec4<f32>(sanitize_hdr(hdr), 1.0);
}
"#;

const PT_DLSS_RR_PACK_WGSL: &str = r#"
struct RrPackUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    dims: vec4<u32>,
    scalars: vec4<f32>,
    fog_color_density: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: RrPackUniforms;

@group(1) @binding(0) var t_albedo: texture_2d<f32>;
@group(1) @binding(1) var t_gbuf: texture_2d<f32>;
@group(1) @binding(2) var t_diff_raw: texture_2d<f32>;
@group(1) @binding(3) var t_spec_raw: texture_2d<f32>;
@group(1) @binding(4) var t_motion: texture_2d<f32>;
@group(1) @binding(5) var out_rr_hdr: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var out_rr_spec_albedo: texture_storage_2d<rgba16float, write>;
@group(1) @binding(7) var out_rr_normal_rough: texture_storage_2d<rgba16float, write>;
@group(1) @binding(8) var out_rr_linear_depth: texture_storage_2d<r32float, write>;
@group(1) @binding(9) var out_rr_spec_hit_dist: texture_storage_2d<r32float, write>;
@group(1) @binding(10) var out_rr_mvec: texture_storage_2d<rgba16float, write>;

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let ok = (c.x == c.x) && (c.y == c.y) && (c.z == c.z);
    return clamp(select(vec3<f32>(0.0), c, ok), vec3<f32>(0.0), vec3<f32>(32.0));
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

fn env_brdf_approx2(f0: vec3<f32>, roughness: f32, ndv: f32) -> vec3<f32> {
    let r = clamp(roughness, 0.04, 1.0);
    let n = clamp(ndv, 0.0, 1.0);
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r4 = r * c0 + c1;
    let a004 = min(r4.x * r4.x, exp2(-9.28 * n)) * r4.x + r4.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r4.zw;
    return clamp(f0 * ab.x + vec3<f32>(ab.y), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn view_dir_at_uv(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let p_near_h = u.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let p_far_h = u.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let ro = p_near_h.xyz / select(1.0, p_near_h.w, abs(p_near_h.w) > 1e-6);
    let p_far = p_far_h.xyz / select(1.0, p_far_h.w, abs(p_far_h.w) > 1e-6);
    return normalize(ro - p_far);
}

@compute @workgroup_size(8, 8, 1)
fn cs_pt_dlss_rr_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = u.dims.xy;
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let fdims = vec2<f32>(max(f32(dims.x), 1.0), max(f32(dims.y), 1.0));
    let uv = (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / fdims;

    let alb = textureLoad(t_albedo, coord, 0);
    let g = textureLoad(t_gbuf, coord, 0);
    let diff = sanitize_hdr(textureLoad(t_diff_raw, coord, 0).rgb);
    let spec = sanitize_hdr(textureLoad(t_spec_raw, coord, 0).rgb);
    let mot = textureLoad(t_motion, coord, 0);

    if (alb.a < 0.0 || g.z < 0.0) {
        textureStore(out_rr_hdr, coord, vec4<f32>(spec, 1.0));
        textureStore(out_rr_spec_albedo, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_rr_normal_rough, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_rr_linear_depth, coord, vec4<f32>(max(u.scalars.x, 100.0), 0.0, 0.0, 0.0));
        textureStore(out_rr_spec_hit_dist, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        textureStore(out_rr_mvec, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    var hdr = diff * max(alb.rgb, vec3<f32>(0.0)) + spec;
    let fog_density = u.fog_color_density.w;
    if (fog_density > 0.0) {
        let fog_factor = 1.0 - exp(-fog_density * max(g.z, 0.0));
        hdr = mix(hdr, u.fog_color_density.rgb, clamp(fog_factor, 0.0, 1.0));
    }
    hdr = sanitize_hdr(hdr);
    let n = oct_decode(g.xy);
    let rough = clamp(g.w, 0.04, 1.0);
    let metallic = clamp(alb.a, 0.0, 1.0);
    // Recover raw surface albedo for metallic Fresnel F0.
    let raw_alb = clamp(alb.rgb / max(1.0 - metallic * 0.85, 0.15), vec3<f32>(0.0), vec3<f32>(1.0));
    let f0 = mix(vec3<f32>(0.04), raw_alb, metallic);
    let v = view_dir_at_uv(uv);
    let ndv = max(dot(n, v), 0.0);
    let spec_alb = env_brdf_approx2(f0, rough, ndv);

    // Streamline expects motion vectors as (prev_uv - curr_uv); SVGF stores (curr_uv - prev_uv).
    textureStore(out_rr_hdr, coord, vec4<f32>(hdr, 1.0));
    textureStore(out_rr_spec_albedo, coord, vec4<f32>(spec_alb, 1.0));
    textureStore(out_rr_normal_rough, coord, vec4<f32>(n, rough));
    textureStore(out_rr_linear_depth, coord, vec4<f32>(max(g.z, 0.01), 0.0, 0.0, 0.0));
    textureStore(out_rr_spec_hit_dist, coord, vec4<f32>(max(mot.z, 0.0), 0.0, 0.0, 0.0));
    textureStore(out_rr_mvec, coord, vec4<f32>(-mot.xy, 0.0, 0.0));
}
"#;

struct PtTargets {
    width: u32,
    height: u32,
    pfx_generation: u64,
    albedo_tex: wgpu::Texture,
    gbuf_tex: wgpu::Texture,
    prev_gbuf_tex: wgpu::Texture,
    refl_gbuf_tex: wgpu::Texture,
    prev_refl_gbuf_tex: wgpu::Texture,
    _diff_raw_tex: wgpu::Texture,
    _spec_raw_tex: wgpu::Texture,
    _motion_tex: wgpu::Texture,
    _diff_hist: [wgpu::Texture; 2],
    _spec_hist: [wgpu::Texture; 2],
    _moments_hist: [wgpu::Texture; 2],
    _atrous_diff: [wgpu::Texture; 2],
    _atrous_spec: [wgpu::Texture; 2],
    rr_hdr_tex: wgpu::Texture,
    rr_spec_albedo_tex: wgpu::Texture,
    rr_normal_rough_tex: wgpu::Texture,
    rr_linear_depth_tex: wgpu::Texture,
    rr_spec_hit_dist_tex: wgpu::Texture,
    rr_mvec_tex: wgpu::Texture,
    trace_io_bg: wgpu::BindGroup,
    temporal_io_bgs: [wgpu::BindGroup; 2],
    atrous_start_bgs: [wgpu::BindGroup; 2],
    atrous_pp_bgs: [[wgpu::BindGroup; 2]; 2],
    modulate_raw_bgs: [wgpu::BindGroup; 2],
    modulate_filtered_bgs: [wgpu::BindGroup; 2],
    rr_pack_io_bg: wgpu::BindGroup,
}

/// Hardware DXR 1.1 progressive path tracer paired with a multi-pass À-Trous SVGF denoiser.
pub struct PathTracerSvgfPass {
    trace_pipeline: wgpu::ComputePipeline,
    temporal_pipeline: wgpu::ComputePipeline,
    atrous_pipeline: wgpu::ComputePipeline,
    modulate_pipeline: wgpu::RenderPipeline,
    rr_pack_pipeline: wgpu::ComputePipeline,
    scene_bgl: wgpu::BindGroupLayout,
    trace_io_bgl: wgpu::BindGroupLayout,
    temporal_io_bgl: wgpu::BindGroupLayout,
    atrous_io_bgl: wgpu::BindGroupLayout,
    modulate_io_bgl: wgpu::BindGroupLayout,
    rr_pack_io_bgl: wgpu::BindGroupLayout,
    pt_ubo: wgpu::Buffer,
    temporal_ubo: wgpu::Buffer,
    temporal_ubo_bg: wgpu::BindGroup,
    atrous_ubo_bufs: [wgpu::Buffer; MAX_ATROUS_PASSES],
    atrous_ubo_bgs: [wgpu::BindGroup; MAX_ATROUS_PASSES],
    modulate_ubo: wgpu::Buffer,
    modulate_ubo_bg: wgpu::BindGroup,
    rr_pack_ubo: wgpu::Buffer,
    rr_pack_ubo_bg: wgpu::BindGroup,
    emissive_buf: wgpu::Buffer,
    scene_bg: Option<(u64, wgpu::BindGroup)>,
    targets: Option<PtTargets>,
    hist_write_idx: usize,
    last_rr_valid: bool,
}

impl PathTracerSvgfPass {
    pub fn new(device: &wgpu::Device, tex_ibl_bgl: &wgpu::BindGroupLayout) -> Self {
        let pt_ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-pt-ubo"),
            contents: bytemuck::bytes_of(&PtUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let temporal_ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-svgf-temporal-ubo"),
            contents: bytemuck::bytes_of(&TemporalUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let modulate_ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-svgf-modulate-ubo"),
            contents: bytemuck::bytes_of(&ModulateUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let rr_pack_ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-pt-rr-pack-ubo"),
            contents: bytemuck::bytes_of(&RrPackUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let emissive_init = [DxrEmissiveEmitter::zeroed(); MAX_EMISSIVE_EMITTERS];
        let emissive_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-pt-emissive-emitters"),
            contents: bytemuck::cast_slice(&emissive_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let ubo_entry = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_ro_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_ro_entry = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage_tex_wo =
            |binding: u32, format: wgpu::TextureFormat| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            };

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pt-scene-bgl"),
            entries: &[
                ubo_entry(0, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    count: None,
                },
                storage_ro_entry(2),
                storage_ro_entry(3),
                storage_ro_entry(4),
                storage_ro_entry(5),
            ],
        });
        let trace_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pt-trace-io-bgl"),
            entries: &[
                storage_tex_wo(0, ALBEDO_FORMAT),
                storage_tex_wo(1, GBUF_FORMAT),
                storage_tex_wo(2, ILLUM_FORMAT),
                storage_tex_wo(3, ILLUM_FORMAT),
                storage_tex_wo(4, MOTION_FORMAT),
                storage_tex_wo(5, GBUF_FORMAT),
            ],
        });

        let temporal_ubo_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-svgf-temporal-ubo-bgl"),
            entries: &[ubo_entry(0, wgpu::ShaderStages::COMPUTE)],
        });
        let temporal_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-svgf-temporal-io-bgl"),
            entries: &[
                tex_ro_entry(0, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(3, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(4, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(5, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(6, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(7, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(8, wgpu::ShaderStages::COMPUTE),
                storage_tex_wo(9, ILLUM_FORMAT),
                storage_tex_wo(10, ILLUM_FORMAT),
                storage_tex_wo(11, ILLUM_FORMAT),
                tex_ro_entry(12, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(13, wgpu::ShaderStages::COMPUTE),
            ],
        });

        let atrous_ubo_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-svgf-atrous-ubo-bgl"),
            entries: &[ubo_entry(0, wgpu::ShaderStages::COMPUTE)],
        });
        let atrous_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-svgf-atrous-io-bgl"),
            entries: &[
                tex_ro_entry(0, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(3, wgpu::ShaderStages::COMPUTE),
                storage_tex_wo(4, ILLUM_FORMAT),
                storage_tex_wo(5, ILLUM_FORMAT),
                tex_ro_entry(6, wgpu::ShaderStages::COMPUTE),
            ],
        });

        let modulate_ubo_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-svgf-modulate-ubo-bgl"),
            entries: &[ubo_entry(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let modulate_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-svgf-modulate-io-bgl"),
            entries: &[
                tex_ro_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_ro_entry(1, wgpu::ShaderStages::FRAGMENT),
                tex_ro_entry(2, wgpu::ShaderStages::FRAGMENT),
                tex_ro_entry(3, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let rr_pack_ubo_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pt-rr-pack-ubo-bgl"),
            entries: &[ubo_entry(0, wgpu::ShaderStages::COMPUTE)],
        });
        let rr_pack_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-pt-rr-pack-io-bgl"),
            entries: &[
                tex_ro_entry(0, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(3, wgpu::ShaderStages::COMPUTE),
                tex_ro_entry(4, wgpu::ShaderStages::COMPUTE),
                storage_tex_wo(5, RR_COLOR_FORMAT),
                storage_tex_wo(6, RR_COLOR_FORMAT),
                storage_tex_wo(7, RR_COLOR_FORMAT),
                storage_tex_wo(8, RR_SCALAR_FORMAT),
                storage_tex_wo(9, RR_SCALAR_FORMAT),
                storage_tex_wo(10, RR_MVEC_FORMAT),
            ],
        });

        let temporal_ubo_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-svgf-temporal-ubo-bg"),
            layout: &temporal_ubo_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: temporal_ubo.as_entire_binding(),
            }],
        });
        let modulate_ubo_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-svgf-modulate-ubo-bg"),
            layout: &modulate_ubo_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: modulate_ubo.as_entire_binding(),
            }],
        });
        let rr_pack_ubo_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pt-rr-pack-ubo-bg"),
            layout: &rr_pack_ubo_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: rr_pack_ubo.as_entire_binding(),
            }],
        });

        let atrous_ubo_bufs: [wgpu::Buffer; MAX_ATROUS_PASSES] = std::array::from_fn(|i| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("zulvox-svgf-atrous-ubo-{i}")),
                contents: bytemuck::bytes_of(&AtrousUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let atrous_ubo_bgs: [wgpu::BindGroup; MAX_ATROUS_PASSES] = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("zulvox-svgf-atrous-ubo-bg-{i}")),
                layout: &atrous_ubo_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: atrous_ubo_bufs[i].as_entire_binding(),
                }],
            })
        });

        let trace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pt-trace-shader"),
            source: wgpu::ShaderSource::Wgsl(PT_TRACE_WGSL.into()),
        });
        let temporal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-svgf-temporal-shader"),
            source: wgpu::ShaderSource::Wgsl(SVGF_TEMPORAL_WGSL.into()),
        });
        let atrous_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-svgf-atrous-shader"),
            source: wgpu::ShaderSource::Wgsl(SVGF_ATROUS_WGSL.into()),
        });
        let modulate_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-svgf-modulate-shader"),
            source: wgpu::ShaderSource::Wgsl(SVGF_MODULATE_WGSL.into()),
        });
        let rr_pack_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pt-rr-pack-shader"),
            source: wgpu::ShaderSource::Wgsl(PT_DLSS_RR_PACK_WGSL.into()),
        });

        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-pt-trace-layout"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&trace_io_bgl), Some(tex_ibl_bgl)],
            immediate_size: 0,
        });
        let temporal_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-svgf-temporal-layout"),
            bind_group_layouts: &[Some(&temporal_ubo_bgl), Some(&temporal_io_bgl)],
            immediate_size: 0,
        });
        let atrous_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-svgf-atrous-layout"),
            bind_group_layouts: &[Some(&atrous_ubo_bgl), Some(&atrous_io_bgl)],
            immediate_size: 0,
        });
        let modulate_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-svgf-modulate-layout"),
            bind_group_layouts: &[Some(&modulate_ubo_bgl), Some(&modulate_io_bgl)],
            immediate_size: 0,
        });
        let rr_pack_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-pt-rr-pack-layout"),
            bind_group_layouts: &[Some(&rr_pack_ubo_bgl), Some(&rr_pack_io_bgl)],
            immediate_size: 0,
        });

        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-pt-trace-pipeline"),
            layout: Some(&trace_layout),
            module: &trace_shader,
            entry_point: Some("cs_pt_trace"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let temporal_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-svgf-temporal-pipeline"),
            layout: Some(&temporal_layout),
            module: &temporal_shader,
            entry_point: Some("cs_svgf_temporal"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let atrous_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-svgf-atrous-pipeline"),
            layout: Some(&atrous_layout),
            module: &atrous_shader,
            entry_point: Some("cs_svgf_atrous"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let modulate_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-svgf-modulate-pipeline"),
            layout: Some(&modulate_layout),
            vertex: wgpu::VertexState {
                module: &modulate_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &modulate_shader,
                entry_point: Some("fs_svgf_modulate"),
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
        let rr_pack_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-pt-rr-pack-pipeline"),
            layout: Some(&rr_pack_layout),
            module: &rr_pack_shader,
            entry_point: Some("cs_pt_dlss_rr_pack"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            trace_pipeline,
            temporal_pipeline,
            atrous_pipeline,
            modulate_pipeline,
            rr_pack_pipeline,
            scene_bgl,
            trace_io_bgl,
            temporal_io_bgl,
            atrous_io_bgl,
            modulate_io_bgl,
            rr_pack_io_bgl,
            pt_ubo,
            temporal_ubo,
            temporal_ubo_bg,
            atrous_ubo_bufs,
            atrous_ubo_bgs,
            modulate_ubo,
            modulate_ubo_bg,
            rr_pack_ubo,
            rr_pack_ubo_bg,
            emissive_buf,
            scene_bg: None,
            targets: None,
            hist_write_idx: 0,
            last_rr_valid: false,
        }
    }

    pub fn reset_history(&mut self) {
        self.hist_write_idx = 0;
        self.last_rr_valid = false;
    }

    pub fn dlss_rr_guides(&self) -> Option<PtDlssRrGuides<'_>> {
        if !self.last_rr_valid {
            return None;
        }
        let t = self.targets.as_ref()?;
        Some(PtDlssRrGuides {
            color: &t.rr_hdr_tex,
            diff_albedo: &t.albedo_tex,
            spec_albedo: &t.rr_spec_albedo_tex,
            normal_roughness: &t.rr_normal_rough_tex,
            linear_depth: &t.rr_linear_depth_tex,
            spec_hit_distance: &t.rr_spec_hit_dist_tex,
            motion_vectors: &t.rr_mvec_tex,
            width: t.width,
            height: t.height,
        })
    }

    fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        pfx_gen: u64,
    ) -> bool {
        let need = self
            .targets
            .as_ref()
            .is_none_or(|t| t.width != width || t.height != height || t.pfx_generation != pfx_gen);
        if !need {
            return false;
        }

        let make_tex = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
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
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let rw_tex = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let gbuf_usage = rw_tex | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;

        let albedo_tex = make_tex("zulvox-pt-albedo", ALBEDO_FORMAT, rw_tex);
        let gbuf_tex = make_tex("zulvox-pt-gbuf", GBUF_FORMAT, gbuf_usage);
        let prev_gbuf_tex = make_tex(
            "zulvox-pt-prev-gbuf",
            GBUF_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let refl_gbuf_tex = make_tex("zulvox-pt-refl-gbuf", GBUF_FORMAT, gbuf_usage);
        let prev_refl_gbuf_tex = make_tex(
            "zulvox-pt-prev-refl-gbuf",
            GBUF_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let diff_raw_tex = make_tex("zulvox-pt-diff-raw", ILLUM_FORMAT, rw_tex);
        let spec_raw_tex = make_tex("zulvox-pt-spec-raw", ILLUM_FORMAT, rw_tex);
        let motion_tex = make_tex("zulvox-pt-motion", MOTION_FORMAT, rw_tex);
        let rr_hdr_tex = make_tex("zulvox-pt-rr-hdr", RR_COLOR_FORMAT, rw_tex);
        let rr_spec_albedo_tex = make_tex("zulvox-pt-rr-spec-albedo", RR_COLOR_FORMAT, rw_tex);
        let rr_normal_rough_tex = make_tex("zulvox-pt-rr-normal-rough", RR_COLOR_FORMAT, rw_tex);
        let rr_linear_depth_tex = make_tex("zulvox-pt-rr-linear-depth", RR_SCALAR_FORMAT, rw_tex);
        let rr_spec_hit_dist_tex = make_tex("zulvox-pt-rr-spec-hit-dist", RR_SCALAR_FORMAT, rw_tex);
        let rr_mvec_tex = make_tex("zulvox-pt-rr-mvec", RR_MVEC_FORMAT, rw_tex);

        let diff_hist = [
            make_tex("zulvox-svgf-diff-hist-0", ILLUM_FORMAT, rw_tex),
            make_tex("zulvox-svgf-diff-hist-1", ILLUM_FORMAT, rw_tex),
        ];
        let spec_hist = [
            make_tex("zulvox-svgf-spec-hist-0", ILLUM_FORMAT, rw_tex),
            make_tex("zulvox-svgf-spec-hist-1", ILLUM_FORMAT, rw_tex),
        ];
        let moments_hist = [
            make_tex("zulvox-svgf-moments-hist-0", ILLUM_FORMAT, rw_tex),
            make_tex("zulvox-svgf-moments-hist-1", ILLUM_FORMAT, rw_tex),
        ];
        let atrous_diff = [
            make_tex("zulvox-svgf-atrous-diff-0", ILLUM_FORMAT, rw_tex),
            make_tex("zulvox-svgf-atrous-diff-1", ILLUM_FORMAT, rw_tex),
        ];
        let atrous_spec = [
            make_tex("zulvox-svgf-atrous-spec-0", ILLUM_FORMAT, rw_tex),
            make_tex("zulvox-svgf-atrous-spec-1", ILLUM_FORMAT, rw_tex),
        ];

        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let albedo_v = view(&albedo_tex);
        let gbuf_v = view(&gbuf_tex);
        let prev_gbuf_v = view(&prev_gbuf_tex);
        let refl_gbuf_v = view(&refl_gbuf_tex);
        let prev_refl_gbuf_v = view(&prev_refl_gbuf_tex);
        let diff_raw_v = view(&diff_raw_tex);
        let spec_raw_v = view(&spec_raw_tex);
        let motion_v = view(&motion_tex);
        let rr_hdr_v = view(&rr_hdr_tex);
        let rr_spec_albedo_v = view(&rr_spec_albedo_tex);
        let rr_normal_rough_v = view(&rr_normal_rough_tex);
        let rr_linear_depth_v = view(&rr_linear_depth_tex);
        let rr_spec_hit_dist_v = view(&rr_spec_hit_dist_tex);
        let rr_mvec_v = view(&rr_mvec_tex);
        let diff_hist_v = [view(&diff_hist[0]), view(&diff_hist[1])];
        let spec_hist_v = [view(&spec_hist[0]), view(&spec_hist[1])];
        let moments_v = [view(&moments_hist[0]), view(&moments_hist[1])];
        let atrous_diff_v = [view(&atrous_diff[0]), view(&atrous_diff[1])];
        let atrous_spec_v = [view(&atrous_spec[0]), view(&atrous_spec[1])];

        fn tv(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(v),
            }
        }

        let trace_io_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pt-trace-io-bg"),
            layout: &self.trace_io_bgl,
            entries: &[
                tv(0, &albedo_v),
                tv(1, &gbuf_v),
                tv(2, &diff_raw_v),
                tv(3, &spec_raw_v),
                tv(4, &motion_v),
                tv(5, &refl_gbuf_v),
            ],
        });

        let temporal_io_bgs: [wgpu::BindGroup; 2] = std::array::from_fn(|write_i| {
            let read_i = 1 - write_i;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("zulvox-svgf-temporal-io-bg-{write_i}")),
                layout: &self.temporal_io_bgl,
                entries: &[
                    tv(0, &gbuf_v),
                    tv(1, &prev_gbuf_v),
                    tv(2, &albedo_v),
                    tv(3, &motion_v),
                    tv(4, &diff_raw_v),
                    tv(5, &spec_raw_v),
                    tv(6, &diff_hist_v[read_i]),
                    tv(7, &spec_hist_v[read_i]),
                    tv(8, &moments_v[read_i]),
                    tv(9, &diff_hist_v[write_i]),
                    tv(10, &spec_hist_v[write_i]),
                    tv(11, &moments_v[write_i]),
                    tv(12, &refl_gbuf_v),
                    tv(13, &prev_refl_gbuf_v),
                ],
            })
        });

        let atrous_start_bgs: [wgpu::BindGroup; 2] = std::array::from_fn(|write_i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("zulvox-svgf-atrous-start-bg-{write_i}")),
                layout: &self.atrous_io_bgl,
                entries: &[
                    tv(0, &diff_hist_v[write_i]),
                    tv(1, &spec_hist_v[write_i]),
                    tv(2, &moments_v[write_i]),
                    tv(3, &gbuf_v),
                    tv(4, &atrous_diff_v[0]),
                    tv(5, &atrous_spec_v[0]),
                    tv(6, &refl_gbuf_v),
                ],
            })
        });

        let atrous_pp_bgs: [[wgpu::BindGroup; 2]; 2] = std::array::from_fn(|write_i| {
            std::array::from_fn(|src| {
                let dst = 1 - src;
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("zulvox-svgf-atrous-pp-bg-{write_i}-{src}")),
                    layout: &self.atrous_io_bgl,
                    entries: &[
                        tv(0, &atrous_diff_v[src]),
                        tv(1, &atrous_spec_v[src]),
                        tv(2, &moments_v[write_i]),
                        tv(3, &gbuf_v),
                        tv(4, &atrous_diff_v[dst]),
                        tv(5, &atrous_spec_v[dst]),
                        tv(6, &refl_gbuf_v),
                    ],
                })
            })
        });

        let modulate_raw_bgs: [wgpu::BindGroup; 2] = std::array::from_fn(|write_i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("zulvox-svgf-modulate-raw-bg-{write_i}")),
                layout: &self.modulate_io_bgl,
                entries: &[
                    tv(0, &diff_hist_v[write_i]),
                    tv(1, &spec_hist_v[write_i]),
                    tv(2, &albedo_v),
                    tv(3, &gbuf_v),
                ],
            })
        });

        let modulate_filtered_bgs: [wgpu::BindGroup; 2] = std::array::from_fn(|slot| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("zulvox-svgf-modulate-filt-bg-{slot}")),
                layout: &self.modulate_io_bgl,
                entries: &[
                    tv(0, &atrous_diff_v[slot]),
                    tv(1, &atrous_spec_v[slot]),
                    tv(2, &albedo_v),
                    tv(3, &gbuf_v),
                ],
            })
        });

        let rr_pack_io_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-pt-rr-pack-io-bg"),
            layout: &self.rr_pack_io_bgl,
            entries: &[
                tv(0, &albedo_v),
                tv(1, &gbuf_v),
                tv(2, &diff_raw_v),
                tv(3, &spec_raw_v),
                tv(4, &motion_v),
                tv(5, &rr_hdr_v),
                tv(6, &rr_spec_albedo_v),
                tv(7, &rr_normal_rough_v),
                tv(8, &rr_linear_depth_v),
                tv(9, &rr_spec_hit_dist_v),
                tv(10, &rr_mvec_v),
            ],
        });

        self.targets = Some(PtTargets {
            width,
            height,
            pfx_generation: pfx_gen,
            albedo_tex,
            gbuf_tex,
            prev_gbuf_tex,
            refl_gbuf_tex,
            prev_refl_gbuf_tex,
            _diff_raw_tex: diff_raw_tex,
            _spec_raw_tex: spec_raw_tex,
            _motion_tex: motion_tex,
            _diff_hist: diff_hist,
            _spec_hist: spec_hist,
            _moments_hist: moments_hist,
            _atrous_diff: atrous_diff,
            _atrous_spec: atrous_spec,
            rr_hdr_tex,
            rr_spec_albedo_tex,
            rr_normal_rough_tex,
            rr_linear_depth_tex,
            rr_spec_hit_dist_tex,
            rr_mvec_tex,
            trace_io_bg,
            temporal_io_bgs,
            atrous_start_bgs,
            atrous_pp_bgs,
            modulate_raw_bgs,
            modulate_filtered_bgs,
            rr_pack_io_bg,
        });
        self.hist_write_idx = 0;
        self.last_rr_valid = false;
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        tlas: &wgpu::Tlas,
        instance_buf: &wgpu::Buffer,
        vertex_buf: &wgpu::Buffer,
        index_buf: &wgpu::Buffer,
        tex_ibl_bg: &wgpu::BindGroup,
        scene_rev: u64,
        cfg: &DxrConfig,
        draws: &[&DxrMeshDraw<'_>],
        lights: &[GpuLight],
        view_proj: Mat4,
        prev_view_proj: Mat4,
        camera_pos: [f32; 3],
        sun_dir_to_sun: Vec3,
        sun_color_intensity: [f32; 4],
        has_sun: bool,
        sky_color: [f32; 3],
        ambient_color: [f32; 3],
        ambient_intensity: f32,
        camera_far: f32,
        ocean_level: Option<f32>,
        ibl_enabled: bool,
        ibl_params: [f32; 4],
        fog_color_density: [f32; 4],
        hdr_color_view: &wgpu::TextureView,
        pfx_generation: u64,
        acc_frames: u32,
        frame_index: u32,
        scene_changed: bool,
        pack_dlss_rr: bool,
        width: u32,
        height: u32,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        if acc_frames > 1 {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }

        let recreated_targets = self.ensure_targets(device, w, h, pfx_generation);
        let need_scene_bg = self
            .scene_bg
            .as_ref()
            .is_none_or(|(rev, _)| *rev != scene_rev);
        if need_scene_bg {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-pt-scene-bg"),
                layout: &self.scene_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.pt_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tlas.as_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: instance_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: vertex_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: index_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.emissive_buf.as_entire_binding(),
                    },
                ],
            });
            self.scene_bg = Some((scene_rev, bg));
        }

        // Extract up to 64 emissive area lights matching TLAS instance indices.
        let (emitters, emissive_count, total_emissive_power) = extract_emissive_emitters(draws);
        queue.write_buffer(&self.emissive_buf, 0, bytemuck::cast_slice(&emitters));

        let mut gpu_lights = [GpuLight::zeroed(); MAX_PT_LIGHTS];
        let l_count = lights.len().min(MAX_PT_LIGHTS);
        if lights.len() <= MAX_PT_LIGHTS {
            gpu_lights[..l_count].copy_from_slice(&lights[..l_count]);
        } else {
            let cam_v = Vec3::from_array(camera_pos);
            let mut ranked: Vec<usize> = (0..lights.len()).collect();
            ranked.sort_by(|&a, &b| {
                let a_dir = lights[a].pos_kind[3] < 0.5;
                let b_dir = lights[b].pos_kind[3] < 0.5;
                if a_dir != b_dir {
                    return b_dir.cmp(&a_dir);
                }
                let da = Vec3::new(
                    lights[a].pos_kind[0],
                    lights[a].pos_kind[1],
                    lights[a].pos_kind[2],
                )
                .distance_squared(cam_v);
                let db = Vec3::new(
                    lights[b].pos_kind[0],
                    lights[b].pos_kind[1],
                    lights[b].pos_kind[2],
                )
                .distance_squared(cam_v);
                da.total_cmp(&db)
            });
            for (dst, src) in ranked.into_iter().take(MAX_PT_LIGHTS).enumerate() {
                gpu_lights[dst] = lights[src];
            }
        }

        let spp = if acc_frames <= 1 {
            cfg.path_trace_spp.max(2).clamp(1, 16)
        } else {
            cfg.path_trace_spp.clamp(1, 16)
        };
        let bounces = cfg.path_trace_bounces.clamp(1, 8);
        let reset_hist = recreated_targets || scene_changed;
        let svgf_passes = if cfg.svgf_enabled {
            cfg.svgf_passes.clamp(0, MAX_ATROUS_PASSES as u32)
        } else {
            0
        };

        let pt_flags = u32::from(ocean_level.is_some()) | (u32::from(ibl_enabled) << 1);
        let max_dist = cfg.max_distance.max(4.0);
        let primary_max_dist = camera_far.max(max_dist).max(4.0);
        let pt_u = PtUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
            sun_dir_enabled: [
                sun_dir_to_sun.x,
                sun_dir_to_sun.y,
                sun_dir_to_sun.z,
                if has_sun { 1.0 } else { 0.0 },
            ],
            sun_color_intensity,
            ambient_sky: [sky_color[0], sky_color[1], sky_color[2], ambient_intensity],
            ambient_ground: [
                ambient_color[0],
                ambient_color[1],
                ambient_color[2],
                ocean_level.unwrap_or(0.0),
            ],
            frame_dims: [w, h, spp, frame_index],
            pt_params: [bounces, acc_frames, l_count as u32, emissive_count],
            pt_extra: [
                u32::from(cfg.mis_emissive_sampling),
                u32::from(cfg.svgf_enabled),
                u32::from(reset_hist),
                pt_flags,
            ],
            pt_scalars: [max_dist, total_emissive_power, primary_max_dist, 0.0],
            ibl_params,
            lights: gpu_lights,
        };
        queue.write_buffer(&self.pt_ubo, 0, bytemuck::bytes_of(&pt_u));

        let temporal_u = TemporalUniforms {
            dims_flags: [w, h, u32::from(reset_hist), u32::from(cfg.svgf_enabled)],
            params: [0.16, 0.90, 0.06, 0.25],
        };
        queue.write_buffer(&self.temporal_ubo, 0, bytemuck::bytes_of(&temporal_u));

        let modulate_u = ModulateUniforms {
            dims: [w, h, 0, 0],
            fog_color_density,
        };
        queue.write_buffer(&self.modulate_ubo, 0, bytemuck::bytes_of(&modulate_u));

        for (pass_idx, ubo_buf) in self
            .atrous_ubo_bufs
            .iter()
            .enumerate()
            .take(svgf_passes as usize)
        {
            let step = 1u32 << pass_idx;
            let atrous_u = AtrousUniforms {
                dims_step: [w, h, step, pass_idx as u32],
                params: [32.0, 0.035, 3.6, 0.9],
            };
            queue.write_buffer(ubo_buf, 0, bytemuck::bytes_of(&atrous_u));
        }

        let targets = self.targets.as_ref().expect("pt targets initialized");
        let scene_bg = &self.scene_bg.as_ref().expect("pt scene bg initialized").1;
        let write_idx = self.hist_write_idx;
        let wg_x = w.div_ceil(8);
        let wg_y = h.div_ceil(8);

        // Pass 1: Hardware DXR path trace into demodulated Rgba32Float buffers.
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zulvox-pt-trace-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.trace_pipeline);
            cpass.set_bind_group(0, scene_bg, &[]);
            cpass.set_bind_group(1, &targets.trace_io_bg, &[]);
            cpass.set_bind_group(2, tex_ibl_bg, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 2: SVGF temporal reprojection, variance estimation, and progressive accumulation.
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zulvox-svgf-temporal-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.temporal_pipeline);
            cpass.set_bind_group(0, &self.temporal_ubo_bg, &[]);
            cpass.set_bind_group(1, &targets.temporal_io_bgs[write_i_clamp(write_idx)], &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 3: Multi-pass À-Trous edge-stopping wavelet filter (step = 1, 2, 4, 8, 16).
        // Skipped completely when cfg.svgf_enabled == false or cfg.svgf_passes == 0.
        if svgf_passes > 0 {
            for pass_idx in 0..svgf_passes as usize {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("zulvox-svgf-atrous-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.atrous_pipeline);
                cpass.set_bind_group(0, &self.atrous_ubo_bgs[pass_idx], &[]);
                if pass_idx == 0 {
                    cpass.set_bind_group(1, &targets.atrous_start_bgs[write_idx], &[]);
                } else {
                    let src = (pass_idx - 1) % 2;
                    cpass.set_bind_group(1, &targets.atrous_pp_bgs[write_idx][src], &[]);
                }
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        // Pass 4: Albedo re-modulation + sky passthrough into hdr_color.
        {
            let mod_bg = if svgf_passes == 0 {
                &targets.modulate_raw_bgs[write_idx]
            } else if svgf_passes % 2 == 1 {
                &targets.modulate_filtered_bgs[0]
            } else {
                &targets.modulate_filtered_bgs[1]
            };
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-svgf-modulate-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr_color_view,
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
            rpass.set_pipeline(&self.modulate_pipeline);
            rpass.set_bind_group(0, &self.modulate_ubo_bg, &[]);
            rpass.set_bind_group(1, mod_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 5 (optional): Pack raw path-traced HDR + G-buffer guides for native NVIDIA DLSS-RR.
        if pack_dlss_rr {
            let rr_u = RrPackUniforms {
                inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
                dims: [w, h, 0, 0],
                scalars: [cfg.max_distance.max(4.0), 0.0, 0.0, 0.0],
                fog_color_density,
            };
            queue.write_buffer(&self.rr_pack_ubo, 0, bytemuck::bytes_of(&rr_u));
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zulvox-pt-dlss-rr-pack-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.rr_pack_pipeline);
            cpass.set_bind_group(0, &self.rr_pack_ubo_bg, &[]);
            cpass.set_bind_group(1, &targets.rr_pack_io_bg, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
            self.last_rr_valid = true;
        } else {
            self.last_rr_valid = false;
        }

        // Copy current G-buffer and reflected G-buffer into previous-frame textures for next reprojection.
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.gbuf_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &targets.prev_gbuf_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.refl_gbuf_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &targets.prev_refl_gbuf_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.hist_write_idx = 1 - write_idx;
    }
}

fn write_i_clamp(idx: usize) -> usize {
    idx.min(1)
}

/// Extracts up to [`MAX_EMISSIVE_EMITTERS`] world-space emissive area-light boxes matching TLAS indices.
pub fn extract_emissive_emitters(
    draws: &[&DxrMeshDraw<'_>],
) -> ([DxrEmissiveEmitter; MAX_EMISSIVE_EMITTERS], u32, f32) {
    let mut found: Vec<DxrEmissiveEmitter> = Vec::new();
    for (inst_idx, d) in draws.iter().enumerate() {
        if d.has_emissive_map && d.emissive_coverage < 0.25 {
            continue;
        }
        let eff_em = if d.has_emissive_map {
            [
                d.emissive[0] * d.emissive_mean_rgb[0],
                d.emissive[1] * d.emissive_mean_rgb[1],
                d.emissive[2] * d.emissive_mean_rgb[2],
            ]
        } else {
            d.emissive
        };
        let max_em = eff_em[0].max(eff_em[1]).max(eff_em[2]);
        if !max_em.is_finite() || max_em <= 0.01 || d.positions.is_empty() {
            continue;
        }
        let mut lmin = Vec3::splat(f32::INFINITY);
        let mut lmax = Vec3::splat(f32::NEG_INFINITY);
        for p in d.positions {
            let v = Vec3::from_array(*p);
            lmin = lmin.min(v);
            lmax = lmax.max(v);
        }
        if !lmin.is_finite() || !lmax.is_finite() {
            continue;
        }
        let mut wmin = Vec3::splat(f32::INFINITY);
        let mut wmax = Vec3::splat(f32::NEG_INFINITY);
        for cx in [lmin.x, lmax.x] {
            for cy in [lmin.y, lmax.y] {
                for cz in [lmin.z, lmax.z] {
                    let wp = d.model.transform_point3(Vec3::new(cx, cy, cz));
                    wmin = wmin.min(wp);
                    wmax = wmax.max(wp);
                }
            }
        }
        let center = (wmin + wmax) * 0.5;
        let half = ((wmax - wmin) * 0.5).max(Vec3::splat(0.02));
        let area = (8.0 * (half.x * half.y + half.y * half.z + half.z * half.x)).max(0.01);
        let em = [eff_em[0].max(0.0), eff_em[1].max(0.0), eff_em[2].max(0.0)];
        let luma = 0.2126 * em[0] + 0.7152 * em[1] + 0.0722 * em[2];
        let power = (luma * area).max(0.001);
        found.push(DxrEmissiveEmitter {
            center_area: [center.x, center.y, center.z, area],
            half_extents_pad: [half.x, half.y, half.z, 0.0],
            emissive_power: [em[0], em[1], em[2], power],
            inst_id_pad: [inst_idx as u32, 0, 0, 0],
        });
    }
    found.sort_by(|a, b| {
        b.emissive_power[3]
            .partial_cmp(&a.emissive_power[3])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    found.truncate(MAX_EMISSIVE_EMITTERS);

    let mut out = [DxrEmissiveEmitter::zeroed(); MAX_EMISSIVE_EMITTERS];
    let mut total_power = 0.0_f32;
    for (i, e) in found.iter().enumerate() {
        out[i] = *e;
        total_power += e.emissive_power[3];
    }
    (out, found.len() as u32, total_power)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pt_wgsl_contracts_and_mr_scaling() {
        assert!(
            !PT_TRACE_WGSL.contains("RAY_FLAG_FORCE_OPAQUE"),
            "PT_TRACE_WGSL must not contain RAY_FLAG_FORCE_OPAQUE"
        );
        assert!(
            PT_TRACE_WGSL.contains("RAY_FLAG_TERMINATE_ON_FIRST_HIT"),
            "trace_occluded must preserve RAY_FLAG_TERMINATE_ON_FIRST_HIT"
        );
        assert_eq!(
            PT_TRACE_WGSL.matches("candidate_alpha_pass(").count(),
            6,
            "1 fn definition + 5 rayQueryProceed calls must invoke candidate_alpha_pass"
        );
        assert!(
            PT_TRACE_WGSL.contains("roughness = clamp(roughness * mr.g, 0.04, 1.0);"),
            "PT_TRACE_WGSL must multiply roughness by mr.g"
        );
        assert!(
            PT_TRACE_WGSL.contains("metallic = clamp(metallic * mr.b, 0.0, 1.0);"),
            "PT_TRACE_WGSL must multiply metallic by mr.b"
        );
        assert!(
            PT_TRACE_WGSL.contains("if (surf0.is_custom)")
                && PT_TRACE_WGSL.contains("textureLoad(t_hdr_src, coord, 0)"),
            "PT_TRACE_WGSL must preserve custom shader HDR passthrough"
        );
        assert!(
            SVGF_MODULATE_WGSL.contains("if (alb.a < 0.0 || g.z < 0.0)"),
            "SVGF_MODULATE_WGSL must pass through custom/sky spec undisturbed"
        );
        assert!(
            SVGF_ATROUS_WGSL.contains("rough_c > 0.28"),
            "SVGF_ATROUS_WGSL must limit specular À-Trous steps on glossy dielectric floors"
        );
    }

    #[test]
    fn pt_shaders_validate_with_naga_wgpu() {
        let instance = crate::create_wgpu_instance();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            }))
        else {
            return;
        };
        if let Ok((device, _)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        {
            for (name, src) in [
                ("SVGF_TEMPORAL_WGSL", SVGF_TEMPORAL_WGSL),
                ("SVGF_ATROUS_WGSL", SVGF_ATROUS_WGSL),
                ("SVGF_MODULATE_WGSL", SVGF_MODULATE_WGSL),
                ("PT_DLSS_RR_PACK_WGSL", PT_DLSS_RR_PACK_WGSL),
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
        let rq_features = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        if adapter.features().contains(rq_features) {
            let mut required_limits =
                wgpu::Limits::default().using_minimum_supported_acceleration_structure_values();
            required_limits.max_storage_textures_per_shader_stage = required_limits
                .max_storage_textures_per_shader_stage
                .max(adapter.limits().max_storage_textures_per_shader_stage);
            if let Ok((device, _)) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("zulvox-pt-trace-test-dev"),
                    required_features: rq_features,
                    required_limits,
                    experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                    ..wgpu::DeviceDescriptor::default()
                }))
            {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("PT_TRACE_WGSL"),
                    source: wgpu::ShaderSource::Wgsl(PT_TRACE_WGSL.into()),
                });
                if let Some(err) = pollster::block_on(scope.pop()) {
                    panic!("PT_TRACE_WGSL WGSL validation failed: {err}");
                }
            }
        }
    }
}
