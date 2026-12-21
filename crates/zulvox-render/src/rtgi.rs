use std::collections::hash_map::DefaultHasher;
use std::f32::consts::PI;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::RtGiConfig;

use crate::ibl::f32_to_f16;
use crate::postfx::{HDR_COLOR_FORMAT, HDR_DEPTH_FORMAT};
use crate::renderer::GpuLight;

const MAX_VOXEL_HDR: f32 = 16.0;

pub struct VoxelMeshInput<'a> {
    pub positions: &'a [[f32; 3]],
    pub normals: &'a [[f32; 3]],
    pub colors: &'a [[f32; 4]],
    pub indices: &'a [u32],
    pub model: Mat4,
    pub normal_mat: Mat4,
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RtGiUniforms {
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    /// `bounds_min.xyz, voxel_size`.
    pub bounds_min_vsize: [f32; 4],
    /// `inv_bounds_size.xyz, resolution`.
    pub inv_bounds_res: [f32; 4],
    /// `max_distance, rays_per_pixel, width, height`.
    pub trace_params: [f32; 4],
    /// `intensity, 0, 0, 0`.
    pub apply_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<RtGiUniforms>() == 144);

const RTGI_SHADER_WGSL: &str = r#"
struct RtGiUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    bounds_min_vsize: vec4<f32>,
    inv_bounds_res: vec4<f32>,
    trace_params: vec4<f32>,
    apply_params: vec4<f32>,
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

@group(0) @binding(0)
var<uniform> gi: RtGiUniforms;

@group(1) @binding(0)
var t_normal_rough: texture_2d<f32>;
@group(1) @binding(1)
var t_depth: texture_depth_2d;
@group(1) @binding(2)
var t_gi_radiance: texture_3d<f32>;
@group(1) @binding(3)
var s_linear: sampler;

@fragment
fn fs_rtgi(in: FullscreenOut) -> @location(0) vec4<f32> {
    let full_dim = vec2<i32>(max(i32(gi.trace_params.z), 1), max(i32(gi.trace_params.w), 1));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let nr = textureLoad(t_normal_rough, coord, 0);
    let depth = textureLoad(t_depth, coord, 0);
    if (nr.b < 0.0 || depth >= 0.99999) {
        return vec4<f32>(0.0);
    }

    let sample_uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(full_dim);
    let world_pos = reconstruct_world_pos(sample_uv, depth, gi.inv_view_proj);
    let n = oct_decode(nr.xy);

    let voxel_size = max(gi.bounds_min_vsize.w, 0.05);
    let max_dist = max(gi.trace_params.x, voxel_size * 2.0);
    let rays = clamp(i32(round(gi.trace_params.y)), 1, 16);
    let bmin = gi.bounds_min_vsize.xyz;
    let inv_bspan = gi.inv_bounds_res.xyz;

    let ign = fract(52.9829189 * fract(dot(floor(in.clip_pos.xy), vec2<f32>(0.06711056, 0.00583715))));
    let rot_ang = ign * 6.2831853;
    let up_h = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.99);
    let t0 = normalize(cross(up_h, n));
    let b0 = cross(n, t0);
    let ca = cos(rot_ang);
    let sa = sin(rot_ang);
    let t_axis = t0 * ca + b0 * sa;
    let b_axis = -t0 * sa + b0 * ca;

    let origin = world_pos + n * (voxel_size * 1.25);
    let step_len = voxel_size * 0.65;
    let max_steps = clamp(i32(ceil(max_dist / max(step_len, 0.05))), 4, 48);

    var acc = vec3<f32>(0.0);
    for (var r = 0; r < 16; r = r + 1) {
        if (r >= rays) {
            break;
        }
        let u1 = (f32(r) + 0.5) / f32(rays);
        let phi = f32(r) * 2.39996323 + rot_ang;
        let cos_t = sqrt(clamp(u1, 0.02, 1.0));
        let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        let dir = normalize(t_axis * (cos(phi) * sin_t) + b_axis * (sin(phi) * sin_t) + n * cos_t);

        var ray_rad = vec3<f32>(0.0);
        var trans = 1.0;
        for (var s = 0; s < 48; s = s + 1) {
            if (s >= max_steps) {
                break;
            }
            let dist = f32(s) * step_len;
            if (dist > max_dist) {
                break;
            }
            let p = origin + dir * dist;
            let uvw = (p - bmin) * inv_bspan;
            if (uvw.x < 0.0 || uvw.x > 1.0 || uvw.y < 0.0 || uvw.y > 1.0 || uvw.z < 0.0 || uvw.z > 1.0) {
                break;
            }
            let vox = textureSampleLevel(t_gi_radiance, s_linear, uvw, 0.0);
            let occ = clamp(vox.a, 0.0, 1.0);
            if (occ > 0.01) {
                // RGB is pre-multiplied by occupancy on upload (empty voxels = 0,0,0,0).
                ray_rad = ray_rad + max(vox.rgb, vec3<f32>(0.0)) * trans;
                trans = trans * (1.0 - occ);
                if (trans < 0.04) {
                    break;
                }
            }
        }
        acc = acc + ray_rad;
    }

    let avg = acc / f32(rays);
    return vec4<f32>(min(avg, vec3<f32>(16.0)), 1.0);
}
"#;

const RTGI_BLUR_WGSL: &str = r#"
struct RtGiUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    bounds_min_vsize: vec4<f32>,
    inv_bounds_res: vec4<f32>,
    trace_params: vec4<f32>,
    apply_params: vec4<f32>,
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

@group(0) @binding(0)
var<uniform> gi: RtGiUniforms;

@group(1) @binding(0)
var t_gi_raw: texture_2d<f32>;
@group(1) @binding(1)
var t_normal_rough: texture_2d<f32>;
@group(1) @binding(2)
var t_depth: texture_depth_2d;

@fragment
fn fs_gi_blur(in: FullscreenOut) -> @location(0) vec4<f32> {
    let full_dim = vec2<i32>(max(i32(gi.trace_params.z), 1), max(i32(gi.trace_params.w), 1));
    let half_dim = vec2<i32>(textureDimensions(t_gi_raw, 0));
    let h_center = clamp(vec2<i32>(in.uv * vec2<f32>(half_dim)), vec2<i32>(0), half_dim - vec2<i32>(1));
    let f_center = clamp(vec2<i32>(in.uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));

    let c_nr = textureLoad(t_normal_rough, f_center, 0);
    let c_depth = textureLoad(t_depth, f_center, 0);
    if (c_nr.b < 0.0 || c_depth >= 0.99999) {
        return vec4<f32>(0.0);
    }
    let c_uv = (vec2<f32>(f_center) + vec2<f32>(0.5)) / vec2<f32>(full_dim);
    let c_pos = reconstruct_world_pos(c_uv, c_depth, gi.inv_view_proj);
    let c_dist = length(c_pos - gi.camera_pos.xyz);
    let c_n = oct_decode(c_nr.xy);
    let depth_sigma = max(gi.bounds_min_vsize.w * 2.5, 0.35);

    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var oy = -2; oy <= 2; oy = oy + 1) {
        for (var ox = -2; ox <= 2; ox = ox + 1) {
            let hc = clamp(h_center + vec2<i32>(ox, oy), vec2<i32>(0), half_dim - vec2<i32>(1));
            let tap_uv = (vec2<f32>(hc) + vec2<f32>(0.5)) / vec2<f32>(half_dim);
            let fc = clamp(vec2<i32>(tap_uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
            let t_nr = textureLoad(t_normal_rough, fc, 0);
            if (t_nr.b < 0.0) {
                continue;
            }
            let tap_z = textureLoad(t_depth, fc, 0);
            let t_pos = reconstruct_world_pos(
                (vec2<f32>(fc) + vec2<f32>(0.5)) / vec2<f32>(full_dim),
                tap_z,
                gi.inv_view_proj,
            );
            let t_dist = length(t_pos - gi.camera_pos.xyz);
            let t_n = oct_decode(t_nr.xy);

            let spatial_w = exp(-f32(ox * ox + oy * oy) * 0.22);
            let depth_w = exp(-abs(t_dist - c_dist) / depth_sigma);
            let norm_w = pow(max(dot(c_n, t_n), 0.0), 8.0);
            let w = spatial_w * depth_w * norm_w;
            sum = sum + max(textureLoad(t_gi_raw, hc, 0).rgb, vec3<f32>(0.0)) * w;
            wsum = wsum + w;
        }
    }
    let avg = select(vec3<f32>(0.0), sum / max(wsum, 1e-5), wsum > 1e-5);
    return vec4<f32>(min(avg, vec3<f32>(16.0)), 1.0);
}
"#;

const RTGI_APPLY_WGSL: &str = r#"
struct RtGiUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    bounds_min_vsize: vec4<f32>,
    inv_bounds_res: vec4<f32>,
    trace_params: vec4<f32>,
    apply_params: vec4<f32>,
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
var<uniform> gi: RtGiUniforms;

@group(1) @binding(0)
var t_gi_blur: texture_2d<f32>;
@group(1) @binding(1)
var t_normal_rough: texture_2d<f32>;
@group(1) @binding(2)
var s_linear: sampler;

@fragment
fn fs_gi_apply(in: FullscreenOut) -> @location(0) vec4<f32> {
    let full_dim = vec2<i32>(max(i32(gi.trace_params.z), 1), max(i32(gi.trace_params.w), 1));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let nr = textureLoad(t_normal_rough, coord, 0);
    if (nr.b < 0.0) {
        discard;
    }
    let rad = max(textureSampleLevel(t_gi_blur, s_linear, in.uv, 0.0).rgb, vec3<f32>(0.0));
    return vec4<f32>(rad * max(gi.apply_params.x, 0.0) * 0.5, 1.0);
}
"#;

#[derive(Clone, Copy, Default)]
struct VoxelCell {
    albedo: [f32; 3],
    emissive: [f32; 3],
    normal: [f32; 3],
    metallic: f32,
    weight: f32,
}

fn clamp_voxel_res(res: u32) -> u32 {
    if res <= 20 {
        16
    } else if res <= 44 {
        32
    } else {
        64
    }
}

fn pack_rgba16f(rgb: [f32; 3], a: f32) -> [u8; 8] {
    let r = f32_to_f16(rgb[0].clamp(0.0, MAX_VOXEL_HDR)).to_le_bytes();
    let g = f32_to_f16(rgb[1].clamp(0.0, MAX_VOXEL_HDR)).to_le_bytes();
    let b = f32_to_f16(rgb[2].clamp(0.0, MAX_VOXEL_HDR)).to_le_bytes();
    let aa = f32_to_f16(a.clamp(0.0, 1.0)).to_le_bytes();
    [r[0], r[1], g[0], g[1], b[0], b[1], aa[0], aa[1]]
}

fn hash_scene_gi(
    res: u32,
    bounces: u32,
    meshes: &[VoxelMeshInput<'_>],
    lights: &[GpuLight],
) -> u64 {
    let mut h = DefaultHasher::new();
    res.hash(&mut h);
    bounces.hash(&mut h);
    lights.len().hash(&mut h);
    for l in lights {
        for v in l
            .pos_kind
            .iter()
            .chain(l.dir_range.iter())
            .chain(l.color_intensity.iter())
            .chain(l.spot_pad.iter())
        {
            v.to_bits().hash(&mut h);
        }
    }
    meshes.len().hash(&mut h);
    for m in meshes {
        m.indices.len().hash(&mut h);
        m.positions.len().hash(&mut h);
        for col in m.model.to_cols_array() {
            col.to_bits().hash(&mut h);
        }
        for v in m.base_color.iter().chain(m.emissive.iter()) {
            v.to_bits().hash(&mut h);
        }
        m.metallic.to_bits().hash(&mut h);
    }
    h.finish()
}

struct VoxelGridMeta {
    res: usize,
    bounds_min: Vec3,
    inv_span: Vec3,
    voxel_size: f32,
}

fn trace_voxel_occluded(occupied: &[bool], grid: &VoxelGridMeta, start: Vec3, end: Vec3) -> bool {
    let diff = end - start;
    let dist = diff.length();
    if dist <= grid.voxel_size * 0.5 {
        return false;
    }
    let dir = diff / dist;
    let step = grid.voxel_size * 0.7;
    let max_t = (dist - grid.voxel_size * 0.65).max(0.0);
    let mut t = 0.0_f32;
    while t < max_t {
        let p = start + dir * t;
        let u = (p - grid.bounds_min) * grid.inv_span;
        if u.x < 0.0 || u.x >= 1.0 || u.y < 0.0 || u.y >= 1.0 || u.z < 0.0 || u.z >= 1.0 {
            return false;
        }
        let ix = (u.x * grid.res as f32) as usize;
        let iy = (u.y * grid.res as f32) as usize;
        let iz = (u.z * grid.res as f32) as usize;
        if occupied[(iz * grid.res + iy) * grid.res + ix] {
            return true;
        }
        t += step;
    }
    false
}

fn trace_voxel_radiance(
    occupied: &[bool],
    rad: &[[f32; 3]],
    grid: &VoxelGridMeta,
    start: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> [f32; 3] {
    let step = grid.voxel_size * 0.75;
    let mut t = 0.0_f32;
    while t < max_dist {
        let p = start + dir * t;
        let u = (p - grid.bounds_min) * grid.inv_span;
        if u.x < 0.0 || u.x >= 1.0 || u.y < 0.0 || u.y >= 1.0 || u.z < 0.0 || u.z >= 1.0 {
            break;
        }
        let ix = (u.x * grid.res as f32) as usize;
        let iy = (u.y * grid.res as f32) as usize;
        let iz = (u.z * grid.res as f32) as usize;
        let idx = (iz * grid.res + iy) * grid.res + ix;
        if occupied[idx] {
            return rad[idx];
        }
        t += step;
    }
    [0.0; 3]
}

fn build_voxel_volume(
    res: u32,
    bounces: u32,
    max_distance: f32,
    meshes: &[VoxelMeshInput<'_>],
    lights: &[GpuLight],
) -> (Vec<u8>, Vec3, Vec3, f32) {
    let rn = res as usize;
    let total = rn * rn * rn;
    if meshes.is_empty() {
        return (
            vec![0u8; total * 8],
            Vec3::splat(-5.0),
            Vec3::splat(10.0),
            10.0 / res as f32,
        );
    }

    let mut bmin = Vec3::splat(f32::MAX);
    let mut bmax = Vec3::splat(f32::MIN);
    for m in meshes {
        for &lp in m.positions {
            let wp = m.model.transform_point3(Vec3::from_array(lp));
            bmin = bmin.min(wp);
            bmax = bmax.max(wp);
        }
    }
    if !bmin.is_finite() || !bmax.is_finite() || bmin.x > bmax.x {
        return (
            vec![0u8; total * 8],
            Vec3::splat(-5.0),
            Vec3::splat(10.0),
            10.0 / res as f32,
        );
    }

    let center = (bmin + bmax) * 0.5;
    let mut span = (bmax - bmin).max(Vec3::splat(2.0));
    let pad = (span.max_element() * 0.08).max(0.5);
    span += Vec3::splat(pad * 2.0);
    // Keep cubic voxels so ray stepping and trilinear filtering stay uniform on all axes.
    let cube_span = span.max_element().clamp(2.0, 80.0);
    let bounds_min = center - Vec3::splat(cube_span * 0.5);
    let bounds_size = Vec3::splat(cube_span);
    let inv_span = Vec3::splat(1.0 / cube_span);
    let voxel_size = cube_span / res as f32;
    let grid = VoxelGridMeta {
        res: rn,
        bounds_min,
        inv_span,
        voxel_size,
    };

    let mut cells = vec![VoxelCell::default(); total];
    let sample_spacing = (voxel_size * 0.45).max(0.05);

    for m in meshes {
        let base = [
            m.base_color[0].max(0.0),
            m.base_color[1].max(0.0),
            m.base_color[2].max(0.0),
        ];
        let em = [
            m.emissive[0].max(0.0),
            m.emissive[1].max(0.0),
            m.emissive[2].max(0.0),
        ];
        let metallic = m.metallic.clamp(0.0, 1.0);
        for tri in m.indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= m.positions.len() || i1 >= m.positions.len() || i2 >= m.positions.len() {
                continue;
            }
            let p0 = m.model.transform_point3(Vec3::from_array(m.positions[i0]));
            let p1 = m.model.transform_point3(Vec3::from_array(m.positions[i1]));
            let p2 = m.model.transform_point3(Vec3::from_array(m.positions[i2]));
            let n_face = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::ZERO);
            let n0 = m
                .normals
                .get(i0)
                .map(|n| {
                    m.normal_mat
                        .transform_vector3(Vec3::from_array(*n))
                        .normalize_or(n_face)
                })
                .unwrap_or(n_face);
            let c0 = m.colors.get(i0).copied().unwrap_or([1.0; 4]);
            let alb = [base[0] * c0[0], base[1] * c0[1], base[2] * c0[2]];

            let max_edge = (p1 - p0)
                .length()
                .max((p2 - p1).length())
                .max((p0 - p2).length());
            let steps = ((max_edge / sample_spacing).ceil() as usize).clamp(1, 28);
            for a in 0..=steps {
                let fa = a as f32 / steps as f32;
                let max_b = steps - a;
                for b in 0..=max_b {
                    let fb = b as f32 / steps as f32;
                    let fc = (1.0 - fa - fb).max(0.0);
                    let p = p0 * fc + p1 * fa + p2 * fb;
                    let u = (p - bounds_min) * inv_span;
                    if u.x < 0.0 || u.x >= 1.0 || u.y < 0.0 || u.y >= 1.0 || u.z < 0.0 || u.z >= 1.0
                    {
                        continue;
                    }
                    let ix = (u.x * rn as f32) as usize;
                    let iy = (u.y * rn as f32) as usize;
                    let iz = (u.z * rn as f32) as usize;
                    let cell = &mut cells[(iz * rn + iy) * rn + ix];
                    cell.albedo[0] += alb[0];
                    cell.albedo[1] += alb[1];
                    cell.albedo[2] += alb[2];
                    cell.emissive[0] += em[0];
                    cell.emissive[1] += em[1];
                    cell.emissive[2] += em[2];
                    cell.normal[0] += n0.x;
                    cell.normal[1] += n0.y;
                    cell.normal[2] += n0.z;
                    cell.metallic += metallic;
                    cell.weight += 1.0;
                }
            }
        }
    }

    let mut occupied = vec![false; total];
    let mut surface_indices = Vec::new();
    let mut albedos = vec![[0.0_f32; 3]; total];
    let mut metallics = vec![0.0_f32; total];
    let mut normals = vec![Vec3::ZERO; total];
    let mut valid_normal = vec![false; total];
    let mut direct_rad = vec![[0.0_f32; 3]; total];

    for idx in 0..total {
        let c = cells[idx];
        if c.weight <= 0.0 {
            continue;
        }
        let inv_w = 1.0 / c.weight;
        occupied[idx] = true;
        surface_indices.push(idx);
        albedos[idx] = [
            c.albedo[0] * inv_w,
            c.albedo[1] * inv_w,
            c.albedo[2] * inv_w,
        ];
        metallics[idx] = (c.metallic * inv_w).clamp(0.0, 1.0);
        let n_avg = Vec3::new(
            c.normal[0] * inv_w,
            c.normal[1] * inv_w,
            c.normal[2] * inv_w,
        );
        if n_avg.length() >= 0.25 {
            normals[idx] = n_avg.normalize();
            valid_normal[idx] = true;
        } else {
            normals[idx] = Vec3::Y;
            valid_normal[idx] = false;
        }
        direct_rad[idx] = [
            (c.emissive[0] * inv_w).clamp(0.0, MAX_VOXEL_HDR),
            (c.emissive[1] * inv_w).clamp(0.0, MAX_VOXEL_HDR),
            (c.emissive[2] * inv_w).clamp(0.0, MAX_VOXEL_HDR),
        ];
    }

    // Direct illumination with voxel shadow rays.
    for &idx in &surface_indices {
        let iz = idx / (rn * rn);
        let rem = idx % (rn * rn);
        let iy = rem / rn;
        let ix = rem % rn;
        let cell_pos =
            bounds_min + Vec3::new(ix as f32 + 0.5, iy as f32 + 0.5, iz as f32 + 0.5) * voxel_size;
        let n = normals[idx];
        let has_n = valid_normal[idx];
        let alb = albedos[idx];
        let diff_mul = (1.0 - metallics[idx]) / PI;
        let mut rad = direct_rad[idx];

        for l in lights {
            let kind = l.pos_kind[3];
            let (l_dir, atten, shadow_end) = if kind > 0.5 {
                let lpos = Vec3::new(l.pos_kind[0], l.pos_kind[1], l.pos_kind[2]);
                let to_l = lpos - cell_pos;
                let dist = to_l.length().max(0.001);
                let dir = to_l / dist;
                let range = l.dir_range[3].max(1.0);
                let falloff = (1.0 - dist / range).clamp(0.0, 1.0);
                let mut a = (falloff * falloff) / (1.0 + 0.09 * dist + 0.032 * dist * dist);
                if kind > 1.5 {
                    let sdir = Vec3::new(l.dir_range[0], l.dir_range[1], l.dir_range[2])
                        .normalize_or(Vec3::NEG_Y);
                    let spot_cos = (-dir).dot(sdir);
                    let outer = l.spot_pad[0];
                    let inner = (outer + 0.15).min(0.999);
                    a *= ((spot_cos - outer) / (inner - outer).max(0.001)).clamp(0.0, 1.0);
                }
                (dir, a, lpos)
            } else {
                let dir = Vec3::new(-l.dir_range[0], -l.dir_range[1], -l.dir_range[2])
                    .normalize_or(Vec3::Y);
                (dir, 1.0, cell_pos + dir * cube_span)
            };

            if atten <= 1e-4 {
                continue;
            }
            let n_dot_l = if has_n { n.dot(l_dir).max(0.0) } else { 0.65 };
            if n_dot_l <= 0.001 {
                continue;
            }
            let ray_start = if has_n {
                cell_pos + n * (voxel_size * 1.15)
            } else {
                cell_pos + l_dir * (voxel_size * 1.15)
            };
            if trace_voxel_occluded(&occupied, &grid, ray_start, shadow_end) {
                continue;
            }
            let intensity = l.color_intensity[3] * atten * n_dot_l * diff_mul;
            rad[0] += alb[0] * l.color_intensity[0] * intensity;
            rad[1] += alb[1] * l.color_intensity[1] * intensity;
            rad[2] += alb[2] * l.color_intensity[2] * intensity;
        }
        direct_rad[idx] = [
            rad[0].clamp(0.0, MAX_VOXEL_HDR),
            rad[1].clamp(0.0, MAX_VOXEL_HDR),
            rad[2].clamp(0.0, MAX_VOXEL_HDR),
        ];
    }

    // Deterministic multi-bounce diffuse propagation across the 3D grid.
    let mut current_rad = direct_rad.clone();
    let bounce_iters = bounces.saturating_sub(1).min(4);
    let bounce_dirs: [Vec3; 14] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(1.0, 1.0, 1.0).normalize(),
        Vec3::new(-1.0, 1.0, 1.0).normalize(),
        Vec3::new(1.0, -1.0, 1.0).normalize(),
        Vec3::new(-1.0, -1.0, 1.0).normalize(),
        Vec3::new(1.0, 1.0, -1.0).normalize(),
        Vec3::new(-1.0, 1.0, -1.0).normalize(),
        Vec3::new(1.0, -1.0, -1.0).normalize(),
        Vec3::new(-1.0, -1.0, -1.0).normalize(),
    ];
    let prop_dist = max_distance.clamp(voxel_size * 2.0, cube_span);

    for _ in 0..bounce_iters {
        let prev = current_rad.clone();
        for &idx in &surface_indices {
            let iz = idx / (rn * rn);
            let rem = idx % (rn * rn);
            let iy = rem / rn;
            let ix = rem % rn;
            let cell_pos = bounds_min
                + Vec3::new(ix as f32 + 0.5, iy as f32 + 0.5, iz as f32 + 0.5) * voxel_size;
            let n = normals[idx];
            let has_n = valid_normal[idx];
            let mut gather = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for &d in &bounce_dirs {
                let w = if has_n { d.dot(n).max(0.0) } else { 0.5 };
                if w <= 0.01 {
                    continue;
                }
                let start = cell_pos + d * (voxel_size * 1.15);
                let hit = trace_voxel_radiance(&occupied, &prev, &grid, start, d, prop_dist);
                gather[0] += hit[0] * w;
                gather[1] += hit[1] * w;
                gather[2] += hit[2] * w;
                wsum += w;
            }
            if wsum > 1e-4 {
                let inv_w = 1.0 / wsum;
                let alb = albedos[idx];
                let diff = 1.0 - metallics[idx];
                current_rad[idx] = [
                    (direct_rad[idx][0] + gather[0] * inv_w * alb[0] * diff)
                        .clamp(0.0, MAX_VOXEL_HDR),
                    (direct_rad[idx][1] + gather[1] * inv_w * alb[1] * diff)
                        .clamp(0.0, MAX_VOXEL_HDR),
                    (direct_rad[idx][2] + gather[2] * inv_w * alb[2] * diff)
                        .clamp(0.0, MAX_VOXEL_HDR),
                ];
            }
        }
    }

    let mut bytes = Vec::with_capacity(total * 8);
    for idx in 0..total {
        if occupied[idx] {
            bytes.extend_from_slice(&pack_rgba16f(current_rad[idx], 1.0));
        } else {
            bytes.extend_from_slice(&[0u8; 8]);
        }
    }
    (bytes, bounds_min, bounds_size, voxel_size)
}

struct RtGiTargets {
    width: u32,
    height: u32,
    pfx_gen: u64,
    _raw_tex: wgpu::Texture,
    raw_view: wgpu::TextureView,
    _blur_tex: wgpu::Texture,
    pub blur_view: wgpu::TextureView,
    blur_gen: u64,
    blur_bg: wgpu::BindGroup,
    apply_bg: wgpu::BindGroup,
    cached_trace_key: Option<(u64, u64)>,
    trace_bg: Option<wgpu::BindGroup>,
}

pub struct RtGiPass {
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    trace_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    apply_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    trace_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
    apply_pipeline: wgpu::RenderPipeline,
    _fallback_tex: wgpu::Texture,
    pub fallback_view: wgpu::TextureView,
    voxel_tex: Option<wgpu::Texture>,
    voxel_view: Option<wgpu::TextureView>,
    voxel_res: u32,
    voxel_gen: u64,
    cached_scene_hash: Option<u64>,
    bounds_min: Vec3,
    bounds_size: Vec3,
    voxel_size: f32,
    targets: Option<RtGiTargets>,
    next_gen: u64,
}

impl RtGiPass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-rtgi-u-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<RtGiUniforms>() as u64),
                },
                count: None,
            }],
        });
        let tex2d_unfilt = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let tex2d_depth = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-rtgi-trace-bgl"),
            entries: &[
                tex2d_unfilt(0),
                tex2d_depth(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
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
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-rtgi-blur-bgl"),
            entries: &[tex2d_unfilt(0), tex2d_unfilt(1), tex2d_depth(2)],
        });
        let apply_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-rtgi-apply-bgl"),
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
                tex2d_unfilt(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-rtgi-ubo"),
            contents: bytemuck::bytes_of(&RtGiUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-rtgi-u-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-rtgi-linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });

        let make_pipe = |label: &str,
                         src_bgl: &wgpu::BindGroupLayout,
                         wgsl: &str,
                         entry: &str,
                         blend: Option<wgpu::BlendState>,
                         with_depth: bool| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&uniform_bgl), Some(src_bgl)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: with_depth.then_some(wgpu::DepthStencilState {
                    format: HDR_DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_COLOR_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let trace_pipeline = make_pipe(
            "zulvox-rtgi-trace",
            &trace_bgl,
            RTGI_SHADER_WGSL,
            "fs_rtgi",
            None,
            false,
        );
        let blur_pipeline = make_pipe(
            "zulvox-rtgi-blur",
            &blur_bgl,
            RTGI_BLUR_WGSL,
            "fs_gi_blur",
            None,
            false,
        );
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let apply_pipeline = make_pipe(
            "zulvox-rtgi-apply",
            &apply_bgl,
            RTGI_APPLY_WGSL,
            "fs_gi_apply",
            Some(additive),
            false,
        );

        let fallback_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-rtgi-fallback"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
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
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &fallback_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let fallback_view = fallback_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            uniform_buf,
            uniform_bg,
            trace_bgl,
            blur_bgl,
            apply_bgl,
            sampler,
            trace_pipeline,
            blur_pipeline,
            apply_pipeline,
            _fallback_tex: fallback_tex,
            fallback_view,
            voxel_tex: None,
            voxel_view: None,
            voxel_res: 0,
            voxel_gen: 1,
            cached_scene_hash: None,
            bounds_min: Vec3::splat(-5.0),
            bounds_size: Vec3::splat(10.0),
            voxel_size: 10.0 / 32.0,
            targets: None,
            next_gen: 2,
        }
    }

    pub(crate) fn update_voxel_field(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cfg: &RtGiConfig,
        meshes: &[VoxelMeshInput<'_>],
        lights: &[GpuLight],
    ) {
        let res = clamp_voxel_res(cfg.voxel_resolution);
        let bounces = cfg.bounces.clamp(1, 4);
        let hash = hash_scene_gi(res, bounces, meshes, lights);
        if self.cached_scene_hash == Some(hash) && self.voxel_res == res && self.voxel_tex.is_some()
        {
            return;
        }
        let (bytes, bmin, bsize, vsize) =
            build_voxel_volume(res, bounces, cfg.max_distance, meshes, lights);
        if self.voxel_res != res || self.voxel_tex.is_none() {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-rtgi-voxel-3d"),
                size: wgpu::Extent3d {
                    width: res,
                    height: res,
                    depth_or_array_layers: res,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: HDR_COLOR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("zulvox-rtgi-voxel-3d-view"),
                dimension: Some(wgpu::TextureViewDimension::D3),
                ..wgpu::TextureViewDescriptor::default()
            });
            self.voxel_tex = Some(tex);
            self.voxel_view = Some(view);
            self.voxel_res = res;
            self.voxel_gen += 1;
        }
        if let Some(tex) = self.voxel_tex.as_ref() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(res * 8),
                    rows_per_image: Some(res),
                },
                wgpu::Extent3d {
                    width: res,
                    height: res,
                    depth_or_array_layers: res,
                },
            );
        }
        self.bounds_min = bmin;
        self.bounds_size = bsize;
        self.voxel_size = vsize;
        self.cached_scene_hash = Some(hash);
    }

    pub fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        g_normal_rough_view: &wgpu::TextureView,
        hdr_depth_view: &wgpu::TextureView,
        pfx_targets_gen: u64,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let half_w = (w / 2).max(1);
        let half_h = (h / 2).max(1);

        let needs_rebuild = self
            .targets
            .as_ref()
            .is_none_or(|t| t.width != w || t.height != h || t.pfx_gen != pfx_targets_gen);
        if needs_rebuild {
            let make_half = |label: &str| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: half_w,
                        height: half_h,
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
            let raw_tex = make_half("zulvox-rtgi-raw");
            let blur_tex = make_half("zulvox-rtgi-blur");
            let raw_view = raw_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let blur_view = blur_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let blur_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-rtgi-blur-bg"),
                layout: &self.blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&raw_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(g_normal_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(hdr_depth_view),
                    },
                ],
            });
            let apply_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-rtgi-apply-bg"),
                layout: &self.apply_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&blur_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(g_normal_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            let blur_gen = self.next_gen;
            self.next_gen += 1;
            self.targets = Some(RtGiTargets {
                width: w,
                height: h,
                pfx_gen: pfx_targets_gen,
                _raw_tex: raw_tex,
                raw_view,
                _blur_tex: blur_tex,
                blur_view,
                blur_gen,
                blur_bg,
                apply_bg,
                cached_trace_key: None,
                trace_bg: None,
            });
        }

        let Some(voxel_view) = self.voxel_view.as_ref() else {
            return;
        };
        let trace_key = (pfx_targets_gen, self.voxel_gen);
        let t = self.targets.as_mut().expect("targets initialized");
        if t.cached_trace_key != Some(trace_key) {
            t.trace_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-rtgi-trace-bg"),
                layout: &self.trace_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(g_normal_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(hdr_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(voxel_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            }));
            t.cached_trace_key = Some(trace_key);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_raymarch_and_blur(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cfg: &RtGiConfig,
        view_proj: Mat4,
        camera_pos: [f32; 3],
        width: u32,
        height: u32,
    ) {
        let Some(t) = self.targets.as_ref() else {
            return;
        };
        let Some(trace_bg) = t.trace_bg.as_ref() else {
            return;
        };
        let u = RtGiUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
            bounds_min_vsize: [
                self.bounds_min.x,
                self.bounds_min.y,
                self.bounds_min.z,
                self.voxel_size,
            ],
            inv_bounds_res: [
                1.0 / self.bounds_size.x.max(1e-4),
                1.0 / self.bounds_size.y.max(1e-4),
                1.0 / self.bounds_size.z.max(1e-4),
                self.voxel_res as f32,
            ],
            trace_params: [
                cfg.max_distance.max(0.5),
                cfg.rays_per_pixel.clamp(1, 16) as f32,
                width.max(1) as f32,
                height.max(1) as f32,
            ],
            apply_params: [cfg.intensity.max(0.0), 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-rtgi-trace-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.raw_view,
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
        pass.set_pipeline(&self.trace_pipeline);
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_bind_group(1, trace_bg, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);

        let mut blur = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-rtgi-blur-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.blur_view,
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
        blur.set_pipeline(&self.blur_pipeline);
        blur.set_bind_group(0, &self.uniform_bg, &[]);
        blur.set_bind_group(1, &t.blur_bg, &[]);
        blur.draw(0..3, 0..1);
    }

    /// Additive overlay pass used when RT GI is enabled on the forward renderer without deferred.
    pub fn encode_gi_apply(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hdr_color_view: &wgpu::TextureView,
    ) {
        let Some(t) = self.targets.as_ref() else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-rtgi-apply-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr_color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.apply_pipeline);
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_bind_group(1, &t.apply_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub fn active_gi_view(&self, enabled: bool) -> (&wgpu::TextureView, u64) {
        if enabled && let Some(t) = self.targets.as_ref() {
            (&t.blur_view, t.blur_gen)
        } else {
            (&self.fallback_view, 1)
        }
    }
}
