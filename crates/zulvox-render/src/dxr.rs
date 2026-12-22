//! Real hardware DXR 1.1 inline ray tracing (`enable wgpu_ray_query;`) over `wgpu::Blas`/`Tlas`.
//!
//! Provides a zero-cost stub when the adapter/device lacks `EXPERIMENTAL_RAY_QUERY`.
//! Supports all four [`RayTracingMode`] tiers:
//! 1. `Shadows` (ray-traced sun/point/spot visibility)
//! 2. `Reflections` (DXR shadows + off-screen/behind-camera TLAS reflections + sky fallback)
//! 3. `RtxLighting` (DXR shadows + reflections + cosine-weighted hemisphere bounce GI)
//! 4. `PathTracing` (progressive multi-bounce Monte Carlo path tracer with NEE & accumulation)

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::{DxrConfig, RayTracingMode};

use crate::geometry::Vertex3D;
use crate::pathtracer::PathTracerSvgfPass;
use crate::postfx::{HDR_COLOR_FORMAT, HDR_DEPTH_FORMAT};
use crate::renderer::GpuLight;

const MAX_DXR_LIGHTS: usize = 16;
const INITIAL_TLAS_CAPACITY: u32 = 512;

/// Input descriptor for one opaque static 3D mesh instance to include in the TLAS.
pub struct DxrMeshDraw<'a> {
    pub mesh_key: &'a str,
    pub vb: &'a wgpu::Buffer,
    pub ib: &'a wgpu::Buffer,
    pub positions: &'a [[f32; 3]],
    pub normals: &'a [[f32; 3]],
    pub colors: &'a [[f32; 4]],
    pub indices: &'a [u32],
    pub model: Mat4,
    pub normal_mat: Mat4,
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DxrUniforms {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir_enabled: [f32; 4],
    sun_color_intensity: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    dxr_flags: [u32; 4],  // [mode(1..=4), shadows_on, refl_on, gi_on]
    dxr_params: [f32; 4], // [max_dist, refl_max_rough, refl_intensity, gi_intensity]
    frame_dims: [u32; 4], // [width, height, gi_rays, frame_index]
    pt_params: [u32; 4],  // [bounces, acc_frames, light_count, denoise]
    lights: [GpuLight; MAX_DXR_LIGHTS],
}

const _: () = assert!(std::mem::size_of::<DxrUniforms>() == 1296);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DxrVertex {
    pos_pad: [f32; 4],
    normal_pad: [f32; 4],
    color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DxrVertex>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DxrInstanceMeta {
    albedo_metallic: [f32; 4],
    emissive_roughness: [f32; 4],
    normal_row0: [f32; 4],
    normal_row1: [f32; 4],
    normal_row2: [f32; 4],
    mesh_info: [u32; 4], // [vertex_offset, index_offset, tri_count, pad]
}

const _: () = assert!(std::mem::size_of::<DxrInstanceMeta>() == 96);

const DXR_TRACE_WGSL: &str = r#"
enable wgpu_ray_query;

struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_pad: vec4<f32>,
}

struct DxrUniforms {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_enabled: vec4<f32>,
    sun_color_intensity: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    dxr_flags: vec4<u32>,
    dxr_params: vec4<f32>,
    frame_dims: vec4<u32>,
    pt_params: vec4<u32>,
    lights: array<GpuLight, 16>,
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
}

@group(0) @binding(0)
var<uniform> u: DxrUniforms;
@group(0) @binding(1)
var tlas: acceleration_structure;
@group(0) @binding(2)
var<storage, read> instances: array<DxrInstanceMeta>;
@group(0) @binding(3)
var<storage, read> vertices: array<DxrVertex>;
@group(0) @binding(4)
var<storage, read> indices: array<u32>;

@group(1) @binding(0)
var t_normal_rough: texture_2d<f32>;
@group(1) @binding(1)
var t_depth: texture_depth_2d;
@group(1) @binding(2)
var t_hdr_src: texture_2d<f32>;
@group(1) @binding(3)
var out_refl_shadow: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4)
var out_gi_shadow: texture_storage_2d<rgba16float, write>;
@group(1) @binding(5)
var t_prev_pt: texture_2d<f32>;

const PI: f32 = 3.14159265359;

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

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32, inv_vp: mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = inv_vp * ndc;
    let inv_w = select(1.0, 1.0 / wp.w, abs(wp.w) > 1e-6);
    return wp.xyz * inv_w;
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

fn build_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.99);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

fn cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(clamp(u1, 0.0, 1.0));
    let phi = 6.283185307 * u2;
    let basis = build_basis(n);
    let z = sqrt(max(1.0 - u1, 0.0));
    return normalize(basis[0] * (r * cos(phi)) + basis[1] * (r * sin(phi)) + basis[2] * z);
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
    return sanitize_hdr(col);
}

fn trace_occluded(origin: vec3<f32>, dir: vec3<f32>, tmax: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(
        &rq,
        tlas,
        RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.015, max(tmax, 0.05), origin, dir),
    );
    while (rayQueryProceed(&rq)) {}
    let hit = rayQueryGetCommittedIntersection(&rq);
    return hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE;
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
}

fn decode_hit(origin: vec3<f32>, dir: vec3<f32>, t: f32, inst_id: u32, prim_idx: u32, bary: vec2<f32>, front_face: bool) -> HitSurface {
    var surf: HitSurface;
    surf.hit = true;
    surf.pos = origin + dir * t;
    surf.t = t;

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
    // Orient the interpolated world normal into the incoming ray's hemisphere regardless of
    // per-primitive triangle winding (prevents DX12 front_face from flipping curved meshes inward).
    if (dot(wn, -dir) < 0.0) {
        wn = -wn;
    }

    let vcol = (v0.color.rgb * w0 + v1.color.rgb * w1 + v2.color.rgb * w2);
    surf.normal = wn;
    surf.albedo = clamp(inst_meta.albedo_metallic.rgb * vcol, vec3<f32>(0.0), vec3<f32>(1.0));
    surf.metallic = clamp(inst_meta.albedo_metallic.a, 0.0, 1.0);
    surf.roughness = clamp(inst_meta.emissive_roughness.a, 0.04, 1.0);
    surf.emissive = sanitize_hdr(inst_meta.emissive_roughness.rgb);
    return surf;
}

fn eval_direct_lights(surf: HitSurface, view_dir: vec3<f32>, trace_shadows: bool) -> vec3<f32> {
    let n = surf.normal;
    let origin = surf.pos + n * 0.02;
    let diff_col = surf.albedo * (1.0 - surf.metallic);
    let f0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
    let max_dist = max(u.dxr_params.x, 4.0);
    let l_count = min(u.pt_params.z, 16u);
    var radiance = vec3<f32>(0.0);

    for (var i = 0u; i < 16u; i = i + 1u) {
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
            dist_to_light = max(d - 0.05, 0.05);
            let fall = clamp(1.0 - (d / range) * (d / range), 0.0, 1.0);
            atten = (fall * fall) / max(d * d * 0.35 + 1.0, 0.25);
            if (kind == 2) {
                let spot_cos = dot(-l_dir, normalize(light.dir_range.xyz));
                let outer_c = light.spot_pad.x;
                let inner_c = min(outer_c + 0.12, 0.999);
                atten = atten * smoothstep(outer_c, inner_c, spot_cos);
            }
        }

        let ndl = max(dot(n, l_dir), 0.0);
        if (ndl <= 0.0 || atten <= 0.001) {
            continue;
        }
        if (trace_shadows && trace_occluded(origin, l_dir, dist_to_light)) {
            continue;
        }

        let h = normalize(l_dir + view_dir);
        let ndh = max(dot(n, h), 0.0);
        let a2 = pow(max(surf.roughness, 0.06), 4.0);
        let denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let d_ggx = a2 / max(PI * denom * denom, 0.001);
        let spec = f0 * min(d_ggx * 0.25, 4.0);
        let diff = diff_col * (1.0 / PI);
        radiance = radiance + (diff + spec) * l_rgb * (atten * ndl);
    }
    return sanitize_hdr(radiance);
}

fn shade_hit(surf: HitSurface, view_dir: vec3<f32>) -> vec3<f32> {
    let direct = eval_direct_lights(surf, view_dir, true);
    let hemi_t = clamp(surf.normal.y * 0.5 + 0.5, 0.0, 1.0);
    let hemi_col = mix(
        max(u.ambient_ground.rgb, vec3<f32>(0.08)),
        max(u.ambient_sky.rgb, vec3<f32>(0.12)),
        hemi_t,
    );
    let ambient = surf.albedo * (1.0 - surf.metallic * 0.7) * hemi_col * max(u.ambient_sky.w, 0.18);
    return sanitize_hdr(surf.emissive + direct + ambient);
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
fn cs_dxr_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = u.frame_dims.xy;
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let fdims = vec2<f32>(max(f32(dims.x), 1.0), max(f32(dims.y), 1.0));
    let mode = u.dxr_flags.x;
    let shadows_on = u.dxr_flags.y != 0u;
    let refl_on = u.dxr_flags.z != 0u;
    let gi_on = u.dxr_flags.w != 0u;
    let max_dist = max(u.dxr_params.x, 4.0);
    let refl_max_rough = clamp(u.dxr_params.y, 0.05, 1.0);

    var seed = pcg_hash(gid.x + gid.y * 65537u + u.frame_dims.w * 1973u + 1u);

    // Mode 4: Hardware DXR Progressive Multi-Bounce Monte Carlo Path Tracer.
    if (mode == 4u) {
        let bounces = clamp(u.pt_params.x, 1u, 4u);
        let acc_frames = max(u.pt_params.y, 1u);
        let spp = select(4u, 8u, acc_frames <= 1u);
        let rows = select(2.0, 4.0, acc_frames <= 1u);
        var pt_acc = vec3<f32>(0.0);

        for (var s = 0u; s < 8u; s = s + 1u) {
            if (s >= spp) {
                break;
            }
            let jx = (f32(s & 1u) + rand01(&seed)) * 0.5 - 0.5;
            let jy = (f32(s >> 1u) + rand01(&seed)) / rows - 0.5;
            let uv = (vec2<f32>(f32(gid.x) + 0.5 + jx, f32(gid.y) + 0.5 + jy)) / fdims;
            let ray = primary_ray(uv);
            var ro = ray[0];
            var rd = ray[1];
            var throughput = vec3<f32>(1.0);
            var sample_rad = vec3<f32>(0.0);

            for (var b = 0u; b <= 4u; b = b + 1u) {
                if (b > bounces) {
                    break;
                }
                var rq: ray_query;
                rayQueryInitialize(
                    &rq,
                    tlas,
                    RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.005, max_dist, ro, rd),
                );
                while (rayQueryProceed(&rq)) {}
                let hit = rayQueryGetCommittedIntersection(&rq);
                if (hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
                    sample_rad = sample_rad + throughput * sky_radiance(rd);
                    break;
                }
                let surf = decode_hit(
                    ro,
                    rd,
                    hit.t,
                    hit.instance_custom_data,
                    hit.primitive_index,
                    hit.barycentrics,
                    hit.front_face,
                );
                sample_rad = sample_rad + throughput * surf.emissive;
                let direct = eval_direct_lights(surf, -rd, true);
                sample_rad = sample_rad + throughput * direct;

                if (b == bounces) {
                    let hemi_t = clamp(surf.normal.y * 0.5 + 0.5, 0.0, 1.0);
                    let hemi_col = mix(
                        max(u.ambient_ground.rgb, vec3<f32>(0.08)),
                        max(u.ambient_sky.rgb, vec3<f32>(0.12)),
                        hemi_t,
                    );
                    let tail_amb = surf.albedo * (1.0 - surf.metallic * 0.7) * hemi_col * max(u.ambient_sky.w, 0.2);
                    sample_rad = sample_rad + throughput * tail_amb;
                    break;
                }

                // Next bounce: Schlick Fresnel split between specular mirror cone & cosine diffuse.
                let ndv = max(dot(surf.normal, -rd), 0.0);
                let f0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
                let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv, 5.0);
                let f_max = max(fresnel.r, max(fresnel.g, fresnel.b));
                let smooth_boost = (1.0 - surf.roughness) * 0.25;
                let spec_prob = clamp(
                    max(mix(f_max, 0.94, surf.metallic), smooth_boost) * (1.0 - surf.roughness * 0.45),
                    0.08,
                    0.95,
                );
                let pick_spec = rand01(&seed) < spec_prob;
                if (pick_spec) {
                    let mirror = reflect(rd, surf.normal);
                    let jitter_dir = cosine_hemisphere(surf.normal, rand01(&seed), rand01(&seed));
                    let rough2 = surf.roughness * surf.roughness * 0.35;
                    rd = normalize(mix(mirror, jitter_dir, rough2));
                    if (dot(rd, surf.normal) <= 0.01) {
                        rd = mirror;
                    }
                    throughput = throughput * clamp(max(fresnel, f0) / max(spec_prob, 0.08), vec3<f32>(0.0), vec3<f32>(2.2));
                } else {
                    rd = cosine_hemisphere(surf.normal, rand01(&seed), rand01(&seed));
                    let diff_tint = surf.albedo * (1.0 - surf.metallic) * (vec3<f32>(1.0) - fresnel);
                    throughput = throughput * clamp(diff_tint / max(1.0 - spec_prob, 0.08), vec3<f32>(0.0), vec3<f32>(1.5));
                }
                ro = surf.pos + surf.normal * 0.015;
                if (max(throughput.r, max(throughput.g, throughput.b)) < 0.02) {
                    break;
                }
            }
            pt_acc = pt_acc + clamp(sanitize_hdr(sample_rad), vec3<f32>(0.0), vec3<f32>(16.0));
        }

        let curr_pt = pt_acc / f32(spp);
        var final_pt = curr_pt;
        if (acc_frames > 1u) {
            let prev = sanitize_hdr(textureLoad(t_prev_pt, coord, 0).rgb);
            let w = 1.0 / f32(acc_frames);
            final_pt = mix(prev, curr_pt, w);
        }
        textureStore(out_refl_shadow, coord, vec4<f32>(sanitize_hdr(final_pt), 1.0));
        textureStore(out_gi_shadow, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    // Modes 1..=3: Hybrid hardware DXR over rasterized/deferred G-buffer.
    let nr = textureLoad(t_normal_rough, coord, 0);
    let depth = textureLoad(t_depth, coord, 0);
    if (nr.b < 0.0 || depth >= 0.99999) {
        textureStore(out_refl_shadow, coord, vec4<f32>(0.0));
        textureStore(out_gi_shadow, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let uv = (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5)) / fdims;
    let world_pos = reconstruct_world_pos(uv, depth, u.inv_view_proj);
    let roughness = clamp(nr.b, 0.04, 1.0);
    let metallic = clamp(nr.a, 0.0, 1.0);
    let v_vec = normalize(u.camera_pos.xyz - world_pos);
    var n = oct_decode(nr.xy);
    if (dot(n, v_vec) < 0.0) {
        n = -n;
    }
    let cam_dist = length(u.camera_pos.xyz - world_pos);
    let ray_origin = world_pos + n * max(0.015, cam_dist * 0.002);

    // 1. Hardware DXR Shadow Visibility (stored in out_gi_shadow.a).
    var shadow_vis = 1.0;
    if (shadows_on) {
        if (u.sun_dir_enabled.w > 0.5) {
            let sun_dir = normalize(u.sun_dir_enabled.xyz);
            if (dot(n, sun_dir) > 0.0 && trace_occluded(ray_origin, sun_dir, max_dist)) {
                shadow_vis = 0.0;
            }
        } else {
            let l_count = min(u.pt_params.z, 16u);
            var lit_any = 0.0;
            var checked = 0.0;
            for (var i = 0u; i < 4u; i = i + 1u) {
                if (i >= l_count) {
                    break;
                }
                let l = u.lights[i];
                let to_l = l.pos_kind.xyz - world_pos;
                let d = length(to_l);
                if (d > 0.05 && d < l.dir_range.w) {
                    checked = checked + 1.0;
                    if (!trace_occluded(ray_origin, to_l / d, max(d - 0.05, 0.05))) {
                        lit_any = lit_any + 1.0;
                    }
                }
            }
            if (checked > 0.0) {
                shadow_vis = lit_any / checked;
            }
        }
    }

    // 2. Hardware DXR Reflections (supports off-screen & behind-camera geometry!).
    var refl_rgb = vec3<f32>(0.0);
    var refl_w = 0.0;
    let ign = fract(52.9829189 * fract(dot(vec2<f32>(f32(gid.x), f32(gid.y)), vec2<f32>(0.06711056, 0.00583715))));
    if (mode >= 2u && refl_on && roughness <= refl_max_rough) {
        let mirror = reflect(-v_vec, n);
        if (roughness <= 0.12) {
            var rq_r: ray_query;
            rayQueryInitialize(
                &rq_r,
                tlas,
                RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.01, max_dist, ray_origin, mirror),
            );
            while (rayQueryProceed(&rq_r)) {}
            let hit_r = rayQueryGetCommittedIntersection(&rq_r);
            if (hit_r.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
                let surf_r = decode_hit(
                    ray_origin,
                    mirror,
                    hit_r.t,
                    hit_r.instance_custom_data,
                    hit_r.primitive_index,
                    hit_r.barycentrics,
                    hit_r.front_face,
                );
                refl_rgb = shade_hit(surf_r, -mirror);
            } else {
                refl_rgb = sky_radiance(mirror);
            }
        } else {
            let spread = clamp(roughness * roughness * 0.22, 0.0, 0.18);
            var r_acc = vec3<f32>(0.0);
            let basis_r = build_basis(mirror);
            for (var s = 0u; s < 4u; s = s + 1u) {
                let ang = (f32(s) + ign) * 1.5707963;
                let rad = sqrt((f32(s) + 0.5) * 0.25) * spread;
                var r_dir = normalize(mirror + basis_r[0] * (cos(ang) * rad) + basis_r[1] * (sin(ang) * rad));
                if (dot(r_dir, n) <= 0.01) {
                    r_dir = mirror;
                }
                var rq_r: ray_query;
                rayQueryInitialize(
                    &rq_r,
                    tlas,
                    RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.01, max_dist, ray_origin, r_dir),
                );
                while (rayQueryProceed(&rq_r)) {}
                let hit_r = rayQueryGetCommittedIntersection(&rq_r);
                var sample_r = vec3<f32>(0.0);
                if (hit_r.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
                    let surf_r = decode_hit(
                        ray_origin,
                        r_dir,
                        hit_r.t,
                        hit_r.instance_custom_data,
                        hit_r.primitive_index,
                        hit_r.barycentrics,
                        hit_r.front_face,
                    );
                    sample_r = shade_hit(surf_r, -r_dir);
                } else {
                    sample_r = sky_radiance(r_dir);
                }
                r_acc = r_acc + min(sanitize_hdr(sample_r), vec3<f32>(4.0));
            }
            refl_rgb = r_acc * 0.25;
        }

        let ndv = max(dot(n, v_vec), 0.0);
        let f0 = mix(0.04, 0.92, metallic);
        let fresnel = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
        let rough_fade = smoothstep(refl_max_rough, max(refl_max_rough * 0.25, 0.01), roughness);
        // Subtle glossy dielectric sheen boost so smooth non-metallic floors also show reflections.
        let eff_fresnel = max(fresnel, (1.0 - roughness) * 0.14);
        refl_w = clamp(eff_fresnel * rough_fade, 0.0, 0.95);
    }

    // 3. Hardware DXR Multi-Ray Stratified Jittered Cosine Hemisphere GI (mode 3).
    var gi_rgb = vec3<f32>(0.0);
    if (mode == 3u && gi_on) {
        let ign2 = fract(52.9829189 * fract(dot(vec2<f32>(f32(gid.x) + 17.0, f32(gid.y) + 31.0), vec2<f32>(0.06711056, 0.00583715))));
        let gi_rays = clamp(u.frame_dims.z * 6u, 8u, 16u);
        var gi_acc = vec3<f32>(0.0);
        for (var r = 0u; r < 16u; r = r + 1u) {
            if (r >= gi_rays) {
                break;
            }
            let u1 = clamp((f32(r) + fract(ign + f32(r) * 0.75487767)) / f32(gi_rays), 0.001, 0.999);
            let u2 = fract(ign2 + f32(r) * 0.61803398875);
            let g_dir = cosine_hemisphere(n, u1, u2);
            var rq_g: ray_query;
            rayQueryInitialize(
                &rq_g,
                tlas,
                RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.015, max_dist * 0.5, ray_origin, g_dir),
            );
            while (rayQueryProceed(&rq_g)) {}
            let hit_g = rayQueryGetCommittedIntersection(&rq_g);
            var hit_rad = vec3<f32>(0.0);
            if (hit_g.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
                let surf_g = decode_hit(
                    ray_origin,
                    g_dir,
                    hit_g.t,
                    hit_g.instance_custom_data,
                    hit_g.primitive_index,
                    hit_g.barycentrics,
                    hit_g.front_face,
                );
                hit_rad = shade_hit(surf_g, -g_dir);
            } else {
                hit_rad = sky_radiance(g_dir);
            }
            // Clamp per-ray radiance to suppress high-emissive neon fireflies before averaging.
            gi_acc = gi_acc + min(sanitize_hdr(hit_rad), vec3<f32>(1.6));
        }
        gi_rgb = sanitize_hdr(gi_acc / f32(gi_rays));
    }

    textureStore(out_refl_shadow, coord, vec4<f32>(sanitize_hdr(refl_rgb), refl_w));
    textureStore(out_gi_shadow, coord, vec4<f32>(gi_rgb, shadow_vis));
}
"#;

const DXR_APPLY_WGSL: &str = r#"
struct DxrApplyUniforms {
    dxr_flags: vec4<u32>,  // [mode, shadows_on, refl_on, gi_on]
    dxr_params: vec4<f32>, // [max_dist, refl_max_rough, refl_intensity, gi_intensity]
    dims: vec4<f32>,       // [w, h, denoise, 0]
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
var<uniform> u: DxrApplyUniforms;

@group(1) @binding(0)
var t_hdr_src: texture_2d<f32>;
@group(1) @binding(1)
var t_refl_shadow: texture_2d<f32>;
@group(1) @binding(2)
var t_gi_shadow: texture_2d<f32>;
@group(1) @binding(3)
var t_normal_rough: texture_2d<f32>;
@group(1) @binding(4)
var t_depth: texture_depth_2d;

fn sanitize(c: vec3<f32>) -> vec3<f32> {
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

@fragment
fn fs_dxr_apply(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dim_i = vec2<i32>(max(i32(u.dims.x), 1), max(i32(u.dims.y), 1));
    let coord = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), dim_i - vec2<i32>(1));
    let mode = u.dxr_flags.x;

    // Mode 4: Output accumulated path-traced HDR radiance (gentle 3x3 edge-preserving denoise on frame 1).
    if (mode == 4u) {
        var pt = sanitize(textureLoad(t_refl_shadow, coord, 0).rgb);
        let denoise_pt = u.dims.z > 0.5 && u.dims.w <= 1.5;
        if (denoise_pt) {
            let c_nr = textureLoad(t_normal_rough, coord, 0);
            let c_d = textureLoad(t_depth, coord, 0);
            if (c_nr.b >= 0.0 && c_d < 0.99999) {
                let cn = oct_decode(c_nr.xy);
                var pt_acc = pt;
                var pw = 1.0;
                for (var oy = -1; oy <= 1; oy = oy + 1) {
                    for (var ox = -1; ox <= 1; ox = ox + 1) {
                        if (ox == 0 && oy == 0) {
                            continue;
                        }
                        let sc = clamp(coord + vec2<i32>(ox, oy), vec2<i32>(0), dim_i - vec2<i32>(1));
                        let snr = textureLoad(t_normal_rough, sc, 0);
                        if (snr.b < 0.0) {
                            continue;
                        }
                        let sd = textureLoad(t_depth, sc, 0);
                        let sn = oct_decode(snr.xy);
                        let nw = pow(max(dot(cn, sn), 0.0), 16.0);
                        let dw = exp(-abs(sd - c_d) * 200.0);
                        let w = nw * dw * 0.65;
                        pt_acc = pt_acc + sanitize(textureLoad(t_refl_shadow, sc, 0).rgb) * w;
                        pw = pw + w;
                    }
                }
                pt = pt_acc / pw;
            }
        }
        return vec4<f32>(sanitize(pt), 1.0);
    }

    let base_hdr = sanitize(textureLoad(t_hdr_src, coord, 0).rgb);
    let nr = textureLoad(t_normal_rough, coord, 0);
    let c_depth = textureLoad(t_depth, coord, 0);
    if (nr.b < 0.0 || c_depth >= 0.99999) {
        return vec4<f32>(base_hdr, 1.0);
    }

    let denoise = u.dims.z > 0.5;
    let c_n = oct_decode(nr.xy);
    let c_rough = clamp(nr.b, 0.04, 1.0);
    let c_metallic = clamp(nr.a, 0.0, 1.0);
    let c_refl = textureLoad(t_refl_shadow, coord, 0);
    let c_gi = textureLoad(t_gi_shadow, coord, 0);

    var refl_rgb = sanitize(c_refl.rgb);
    var gi_rgb = sanitize(c_gi.rgb);

    // Vertical dense stride-1 bilateral pass (21-tap) following cs_dxr_gi_blur_h (full 21x21 support, zero lattice).
    if (denoise && mode == 3u && u.dxr_flags.w != 0u) {
        var gi_acc = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var oy = -10; oy <= 10; oy = oy + 1) {
            let sc = clamp(coord + vec2<i32>(0, oy), vec2<i32>(0), dim_i - vec2<i32>(1));
            let snr = textureLoad(t_normal_rough, sc, 0);
            if (snr.b < 0.0) {
                continue;
            }
            let sd = textureLoad(t_depth, sc, 0);
            let sn = oct_decode(snr.xy);
            let nw = pow(max(dot(c_n, sn), 0.0), 8.0);
            let dw = exp(-abs(sd - c_depth) * 120.0);
            let sw = exp(-f32(oy * oy) * 0.025);
            let w = nw * dw * sw;
            gi_acc = gi_acc + sanitize(textureLoad(t_gi_shadow, sc, 0).rgb) * w;
            wsum = wsum + w;
        }
        if (wsum > 1e-4) {
            gi_rgb = gi_acc / wsum;
        }
    }

    // 5x5 stride-2 bilateral denoise on glossy reflections (keep mirrors sharp).
    if (denoise && mode >= 2u && u.dxr_flags.z != 0u && c_rough > 0.14) {
        var r_acc = vec3<f32>(0.0);
        var rwsum = 0.0;
        for (var oy = -2; oy <= 2; oy = oy + 1) {
            for (var ox = -2; ox <= 2; ox = ox + 1) {
                let sc = clamp(coord + vec2<i32>(ox * 2, oy * 2), vec2<i32>(0), dim_i - vec2<i32>(1));
                let snr = textureLoad(t_normal_rough, sc, 0);
                if (snr.b < 0.0) {
                    continue;
                }
                let sd = textureLoad(t_depth, sc, 0);
                let sn = oct_decode(snr.xy);
                let nw = pow(max(dot(c_n, sn), 0.0), 6.0);
                let dw = exp(-abs(sd - c_depth) * 120.0);
                let sw = exp(-f32(ox * ox + oy * oy) * 0.18);
                let w = nw * dw * sw;
                r_acc = r_acc + sanitize(textureLoad(t_refl_shadow, sc, 0).rgb) * w;
                rwsum = rwsum + w;
            }
        }
        if (rwsum > 1e-4) {
            refl_rgb = r_acc / rwsum;
        }
    }

    var hdr = base_hdr;
    let hdr_luma = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));
    let emissive_keep = smoothstep(0.9, 2.2, hdr_luma);

    if (u.dxr_flags.y != 0u) {
        let shadow_vis = clamp(c_gi.a, 0.0, 1.0);
        let shadow_factor = mix(mix(0.38, 1.0, shadow_vis), 1.0, emissive_keep);
        hdr = hdr * shadow_factor;
    }

    if (mode == 3u && u.dxr_flags.w != 0u) {
        let gi_diff_w = (1.0 - c_metallic * 0.85) * (1.0 - emissive_keep * 0.9);
        hdr = hdr + gi_rgb * max(u.dxr_params.w, 0.0) * 0.45 * gi_diff_w;
    }

    if (mode >= 2u && u.dxr_flags.z != 0u) {
        let rw = clamp(c_refl.a, 0.0, 0.95) * (1.0 - emissive_keep * 0.85);
        hdr = mix(hdr, refl_rgb * max(u.dxr_params.z, 0.0), rw);
    }

    return vec4<f32>(sanitize(hdr), 1.0);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DxrApplyUniforms {
    dxr_flags: [u32; 4],
    dxr_params: [f32; 4],
    dims: [f32; 4],
}

struct CachedBlas {
    blas: wgpu::Blas,
    size_desc: wgpu::BlasTriangleGeometrySizeDescriptor,
    vertex_offset: u32,
    index_offset: u32,
    tri_count: u32,
    built: bool,
}

const DXR_GI_BLUR_H_WGSL: &str = r#"
@group(0) @binding(0)
var t_gi_shadow: texture_2d<f32>;
@group(0) @binding(1)
var t_normal_rough: texture_2d<f32>;
@group(0) @binding(2)
var t_depth: texture_depth_2d;
@group(0) @binding(3)
var out_gi_h: texture_storage_2d<rgba16float, write>;

fn sanitize(c: vec3<f32>) -> vec3<f32> {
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

@compute @workgroup_size(8, 8, 1)
fn cs_dxr_gi_blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(t_gi_shadow);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let dim_i = vec2<i32>(i32(dims.x), i32(dims.y));
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let c_gi = textureLoad(t_gi_shadow, coord, 0);
    let c_nr = textureLoad(t_normal_rough, coord, 0);
    let c_d = textureLoad(t_depth, coord, 0);
    if (c_nr.b < 0.0 || c_d >= 0.99999) {
        textureStore(out_gi_h, coord, c_gi);
        return;
    }
    let c_n = oct_decode(c_nr.xy);
    var gi_acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var ox = -10; ox <= 10; ox = ox + 1) {
        let sc = clamp(coord + vec2<i32>(ox, 0), vec2<i32>(0), dim_i - vec2<i32>(1));
        let snr = textureLoad(t_normal_rough, sc, 0);
        if (snr.b < 0.0) {
            continue;
        }
        let sd = textureLoad(t_depth, sc, 0);
        let sn = oct_decode(snr.xy);
        let nw = pow(max(dot(c_n, sn), 0.0), 8.0);
        let dw = exp(-abs(sd - c_d) * 120.0);
        let sw = exp(-f32(ox * ox) * 0.025);
        let w = nw * dw * sw;
        gi_acc = gi_acc + sanitize(textureLoad(t_gi_shadow, sc, 0).rgb) * w;
        wsum = wsum + w;
    }
    let out_rgb = select(sanitize(c_gi.rgb), gi_acc / wsum, wsum > 1e-4);
    textureStore(out_gi_h, coord, vec4<f32>(out_rgb, c_gi.a));
}
"#;

struct DxrTargets {
    width: u32,
    height: u32,
    pfx_generation: u64,
    hdr_copy_tex: wgpu::Texture,
    _refl_shadow_tex: wgpu::Texture,
    gi_shadow_tex: wgpu::Texture,
    gi_blur_h_tex: wgpu::Texture,
    pt_history_tex: wgpu::Texture,
    trace_bg: wgpu::BindGroup,
    gi_blur_h_bg: wgpu::BindGroup,
    apply_bg: wgpu::BindGroup,
}

struct DxrGpuState {
    trace_pipeline: wgpu::ComputePipeline,
    gi_blur_h_pipeline: wgpu::ComputePipeline,
    apply_pipeline: wgpu::RenderPipeline,
    scene_bgl: wgpu::BindGroupLayout,
    trace_io_bgl: wgpu::BindGroupLayout,
    gi_blur_h_bgl: wgpu::BindGroupLayout,
    apply_io_bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    apply_ubo: wgpu::Buffer,
    apply_ubo_bg: wgpu::BindGroup,
    tlas: wgpu::Tlas,
    tlas_capacity: u32,
    blas_cache: HashMap<String, CachedBlas>,
    cpu_vertices: Vec<DxrVertex>,
    cpu_indices: Vec<u32>,
    geom_dirty: bool,
    vertex_buf: wgpu::Buffer,
    vertex_cap: usize,
    index_buf: wgpu::Buffer,
    index_cap: usize,
    instance_buf: wgpu::Buffer,
    instance_cap: usize,
    scene_bg: wgpu::BindGroup,
    scene_rev: u64,
    pt_svgf: PathTracerSvgfPass,
    targets: Option<DxrTargets>,
    frame_index: u32,
    acc_frames: u32,
    last_pt_scene_hash: u64,
    last_pt_cam_hash: u64,
}

/// Hardware DXR 1.1 inline ray tracing pass (zero-cost stub when unsupported).
pub struct DxrPass {
    supported: bool,
    gpu: Option<DxrGpuState>,
}

impl DxrPass {
    pub fn stub() -> Self {
        Self {
            supported: false,
            gpu: None,
        }
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-dxr-ubo"),
            contents: bytemuck::bytes_of(&DxrUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let apply_ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-dxr-apply-ubo"),
            contents: bytemuck::bytes_of(&DxrApplyUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-dxr-scene-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let tex_f_entry = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let depth_entry = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let storage_rw_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: HDR_COLOR_FORMAT,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };

        let trace_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-dxr-trace-io-bgl"),
            entries: &[
                tex_f_entry(0, wgpu::ShaderStages::COMPUTE),
                depth_entry(1, wgpu::ShaderStages::COMPUTE),
                tex_f_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_rw_entry(3),
                storage_rw_entry(4),
                tex_f_entry(5, wgpu::ShaderStages::COMPUTE),
            ],
        });

        let apply_ubo_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-dxr-apply-ubo-bgl"),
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
        let apply_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-dxr-apply-io-bgl"),
            entries: &[
                tex_f_entry(0, wgpu::ShaderStages::FRAGMENT),
                tex_f_entry(1, wgpu::ShaderStages::FRAGMENT),
                tex_f_entry(2, wgpu::ShaderStages::FRAGMENT),
                tex_f_entry(3, wgpu::ShaderStages::FRAGMENT),
                depth_entry(4, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let trace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-dxr-trace-shader"),
            source: wgpu::ShaderSource::Wgsl(DXR_TRACE_WGSL.into()),
        });
        let apply_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-dxr-apply-shader"),
            source: wgpu::ShaderSource::Wgsl(DXR_APPLY_WGSL.into()),
        });

        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-dxr-trace-layout"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&trace_io_bgl)],
            immediate_size: 0,
        });
        let apply_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-dxr-apply-layout"),
            bind_group_layouts: &[Some(&apply_ubo_bgl), Some(&apply_io_bgl)],
            immediate_size: 0,
        });

        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-dxr-trace-pipeline"),
            layout: Some(&trace_layout),
            module: &trace_shader,
            entry_point: Some("cs_dxr_trace"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let apply_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-dxr-apply-pipeline"),
            layout: Some(&apply_layout),
            vertex: wgpu::VertexState {
                module: &apply_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &apply_shader,
                entry_point: Some("fs_dxr_apply"),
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

        let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("zulvox-dxr-tlas"),
            max_instances: INITIAL_TLAS_CAPACITY,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });

        let vertex_cap = 4096usize;
        let index_cap = 12288usize;
        let instance_cap = INITIAL_TLAS_CAPACITY as usize;
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-dxr-verts"),
            size: (vertex_cap * std::mem::size_of::<DxrVertex>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-dxr-indices"),
            size: (index_cap * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-dxr-instances"),
            size: (instance_cap * std::mem::size_of::<DxrInstanceMeta>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scene_bg = create_scene_bg(
            device,
            &scene_bgl,
            &uniform_buf,
            &tlas,
            &instance_buf,
            &vertex_buf,
            &index_buf,
        );
        let apply_ubo_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-dxr-apply-ubo-bg"),
            layout: &apply_ubo_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: apply_ubo.as_entire_binding(),
            }],
        });

        let _ = HDR_DEPTH_FORMAT;
        let gi_blur_h_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-dxr-gi-blur-h-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_COLOR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let gi_blur_h_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-dxr-gi-blur-h-wgsl"),
            source: wgpu::ShaderSource::Wgsl(DXR_GI_BLUR_H_WGSL.into()),
        });
        let gi_blur_h_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-dxr-gi-blur-h-layout"),
            bind_group_layouts: &[Some(&gi_blur_h_bgl)],
            immediate_size: 0,
        });
        let gi_blur_h_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-dxr-gi-blur-h-pipeline"),
            layout: Some(&gi_blur_h_layout),
            module: &gi_blur_h_shader,
            entry_point: Some("cs_dxr_gi_blur_h"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pt_svgf = PathTracerSvgfPass::new(device);
        Self {
            supported: true,
            gpu: Some(DxrGpuState {
                trace_pipeline,
                gi_blur_h_pipeline,
                apply_pipeline,
                scene_bgl,
                trace_io_bgl,
                gi_blur_h_bgl,
                apply_io_bgl,
                uniform_buf,
                apply_ubo,
                apply_ubo_bg,
                tlas,
                tlas_capacity: INITIAL_TLAS_CAPACITY,
                blas_cache: HashMap::new(),
                cpu_vertices: Vec::new(),
                cpu_indices: Vec::new(),
                geom_dirty: false,
                vertex_buf,
                vertex_cap,
                index_buf,
                index_cap,
                instance_buf,
                instance_cap,
                scene_bg,
                scene_rev: 1,
                pt_svgf,
                targets: None,
                frame_index: 0,
                acc_frames: 0,
                last_pt_scene_hash: 0,
                last_pt_cam_hash: 0,
            }),
        }
    }

    pub fn is_supported(&self) -> bool {
        self.supported
    }

    pub fn dlss_rr_guides(&self) -> Option<crate::pathtracer::PtDlssRrGuides<'_>> {
        self.gpu.as_ref()?.pt_svgf.dlss_rr_guides()
    }

    pub fn reset_path_tracing(&mut self) {
        if let Some(ref mut gpu) = self.gpu {
            gpu.acc_frames = 0;
            gpu.last_pt_scene_hash = 0;
            gpu.last_pt_cam_hash = 0;
            gpu.pt_svgf.reset_history();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_trace_and_apply(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cfg: &DxrConfig,
        draws: &[DxrMeshDraw<'_>],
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
        hdr_color_tex: &wgpu::Texture,
        hdr_color_view: &wgpu::TextureView,
        normal_rough_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        pfx_generation: u64,
        pack_dlss_rr: bool,
        width: u32,
        height: u32,
    ) {
        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        let mode_id = match cfg.mode {
            RayTracingMode::Off => return,
            RayTracingMode::Shadows => 1u32,
            RayTracingMode::Reflections => 2u32,
            RayTracingMode::RtxLighting => 3u32,
            RayTracingMode::PathTracing => 4u32,
        };
        let w = width.max(1);
        let h = height.max(1);

        // Filter to valid triangle meshes.
        let valid_draws: Vec<&DxrMeshDraw<'_>> = draws
            .iter()
            .filter(|d| d.positions.len() >= 3 && d.indices.len() >= 3 && d.indices.len() % 3 == 0)
            .collect();
        if valid_draws.is_empty() {
            return;
        }

        // Grow TLAS & instance buffer if needed.
        let mut rebuild_scene_bg = false;
        let needed_inst = valid_draws.len() as u32;
        if needed_inst > gpu.tlas_capacity {
            let next_cap = needed_inst.next_power_of_two().max(INITIAL_TLAS_CAPACITY);
            gpu.tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
                label: Some("zulvox-dxr-tlas"),
                max_instances: next_cap,
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            });
            gpu.tlas_capacity = next_cap;
            rebuild_scene_bg = true;
        }
        if valid_draws.len() > gpu.instance_cap {
            let next_cap = valid_draws.len().next_power_of_two().max(512);
            gpu.instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-dxr-instances"),
                size: (next_cap * std::mem::size_of::<DxrInstanceMeta>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.instance_cap = next_cap;
            rebuild_scene_bg = true;
        }

        // Ensure BLASes and flat geometry buffers contain every unique static mesh.
        let mut keys_to_build: Vec<(String, usize)> = Vec::new();
        for (draw_i, d) in valid_draws.iter().enumerate() {
            if !gpu.blas_cache.contains_key(d.mesh_key) {
                let tri_count = (d.indices.len() / 3) as u32;
                let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: d.positions.len() as u32,
                    index_format: Some(wgpu::IndexFormat::Uint32),
                    index_count: Some(d.indices.len() as u32),
                    flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                };
                let blas = device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: Some(d.mesh_key),
                        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: vec![size_desc.clone()],
                    },
                );
                let v_off = gpu.cpu_vertices.len() as u32;
                let i_off = gpu.cpu_indices.len() as u32;
                for vi in 0..d.positions.len() {
                    let p = d.positions[vi];
                    let n = d.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                    let c = d.colors.get(vi).copied().unwrap_or([1.0; 4]);
                    gpu.cpu_vertices.push(DxrVertex {
                        pos_pad: [p[0], p[1], p[2], 0.0],
                        normal_pad: [n[0], n[1], n[2], 0.0],
                        color: c,
                    });
                }
                gpu.cpu_indices.extend_from_slice(d.indices);
                gpu.geom_dirty = true;
                gpu.blas_cache.insert(
                    d.mesh_key.to_string(),
                    CachedBlas {
                        blas,
                        size_desc,
                        vertex_offset: v_off,
                        index_offset: i_off,
                        tri_count,
                        built: false,
                    },
                );
                keys_to_build.push((d.mesh_key.to_string(), draw_i));
            }
        }

        if gpu.geom_dirty {
            if gpu.cpu_vertices.len() > gpu.vertex_cap {
                let next_cap = gpu.cpu_vertices.len().next_power_of_two().max(4096);
                gpu.vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("zulvox-dxr-verts"),
                    size: (next_cap * std::mem::size_of::<DxrVertex>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.vertex_cap = next_cap;
                rebuild_scene_bg = true;
            }
            if gpu.cpu_indices.len() > gpu.index_cap {
                let next_cap = gpu.cpu_indices.len().next_power_of_two().max(12288);
                gpu.index_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("zulvox-dxr-indices"),
                    size: (next_cap * std::mem::size_of::<u32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                gpu.index_cap = next_cap;
                rebuild_scene_bg = true;
            }
            queue.write_buffer(&gpu.vertex_buf, 0, bytemuck::cast_slice(&gpu.cpu_vertices));
            queue.write_buffer(&gpu.index_buf, 0, bytemuck::cast_slice(&gpu.cpu_indices));
            gpu.geom_dirty = false;
        }

        if rebuild_scene_bg {
            gpu.scene_bg = create_scene_bg(
                device,
                &gpu.scene_bgl,
                &gpu.uniform_buf,
                &gpu.tlas,
                &gpu.instance_buf,
                &gpu.vertex_buf,
                &gpu.index_buf,
            );
            gpu.scene_rev = gpu.scene_rev.wrapping_add(1).max(1);
        }

        // Hash scene state separately from camera matrix so camera motion preserves SVGF reprojection.
        let mut scene_hasher = DefaultHasher::new();
        w.hash(&mut scene_hasher);
        h.hash(&mut scene_hasher);
        mode_id.hash(&mut scene_hasher);
        cfg.path_trace_bounces.hash(&mut scene_hasher);
        cfg.path_trace_spp.hash(&mut scene_hasher);
        cfg.svgf_enabled.hash(&mut scene_hasher);
        cfg.svgf_passes.hash(&mut scene_hasher);
        cfg.mis_emissive_sampling.hash(&mut scene_hasher);
        for l in lights {
            for &b in bytemuck::bytes_of(l) {
                b.hash(&mut scene_hasher);
            }
        }
        let mut cam_hasher = DefaultHasher::new();
        for f in view_proj.to_cols_array() {
            f.to_bits().hash(&mut cam_hasher);
        }

        let mut inst_meta = Vec::with_capacity(valid_draws.len());
        for (i, d) in valid_draws.iter().enumerate() {
            let entry = &gpu.blas_cache[d.mesh_key];
            let c = d.model.to_cols_array_2d();
            let xform: [f32; 12] = [
                c[0][0], c[1][0], c[2][0], c[3][0], c[0][1], c[1][1], c[2][1], c[3][1], c[0][2],
                c[1][2], c[2][2], c[3][2],
            ];
            let nc = d.normal_mat.to_cols_array_2d();
            let normal_row0 = [nc[0][0], nc[1][0], nc[2][0], 0.0];
            let normal_row1 = [nc[0][1], nc[1][1], nc[2][1], 0.0];
            let normal_row2 = [nc[0][2], nc[1][2], nc[2][2], 0.0];
            let meta = DxrInstanceMeta {
                albedo_metallic: [
                    d.base_color[0],
                    d.base_color[1],
                    d.base_color[2],
                    d.metallic,
                ],
                emissive_roughness: [d.emissive[0], d.emissive[1], d.emissive[2], d.roughness],
                normal_row0,
                normal_row1,
                normal_row2,
                mesh_info: [entry.vertex_offset, entry.index_offset, entry.tri_count, 0],
            };
            for &b in bytemuck::bytes_of(&xform) {
                b.hash(&mut scene_hasher);
            }
            for &b in bytemuck::bytes_of(&meta) {
                b.hash(&mut scene_hasher);
            }
            inst_meta.push(meta);
            gpu.tlas[i] = Some(wgpu::TlasInstance::new(
                &entry.blas,
                xform,
                (i as u32) & 0x00FF_FFFF,
                0xFF,
                0,
                wgpu::AccelerationStructureInstanceFlags::FORCE_OPAQUE,
            ));
        }
        // Clear any trailing stale slots from previous frames.
        for slot in valid_draws.len()..gpu.tlas_capacity as usize {
            if gpu.tlas[slot].is_some() {
                gpu.tlas[slot] = None;
            }
        }
        queue.write_buffer(&gpu.instance_buf, 0, bytemuck::cast_slice(&inst_meta));

        // Build pending BLASes and current TLAS.
        {
            let entries: Vec<wgpu::BlasBuildEntry<'_>> = keys_to_build
                .iter()
                .map(|(k, draw_i)| {
                    let cached = &gpu.blas_cache[k];
                    let d = valid_draws[*draw_i];
                    wgpu::BlasBuildEntry {
                        blas: &cached.blas,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                            wgpu::BlasTriangleGeometry {
                                size: &cached.size_desc,
                                vertex_buffer: d.vb,
                                first_vertex: 0,
                                vertex_stride: std::mem::size_of::<Vertex3D>() as u64,
                                index_buffer: Some(d.ib),
                                first_index: Some(0),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    }
                })
                .collect();
            encoder.build_acceleration_structures(entries.iter(), std::iter::once(&gpu.tlas));
        }
        for (k, _) in &keys_to_build {
            if let Some(c) = gpu.blas_cache.get_mut(k) {
                c.built = true;
            }
        }
        let _ = gpu.blas_cache.values().all(|c| c.built);

        // Update path-tracing accumulation state (distinguish scene edits from camera motion).
        let pt_scene_hash = scene_hasher.finish();
        let pt_cam_hash = cam_hasher.finish();
        let scene_changed = gpu.acc_frames == 0 || pt_scene_hash != gpu.last_pt_scene_hash;
        if mode_id == 4 && !scene_changed && pt_cam_hash == gpu.last_pt_cam_hash {
            gpu.acc_frames = gpu.acc_frames.saturating_add(1).min(256);
        } else {
            gpu.acc_frames = 1;
        }
        gpu.last_pt_scene_hash = pt_scene_hash;
        gpu.last_pt_cam_hash = pt_cam_hash;
        gpu.frame_index = gpu.frame_index.wrapping_add(1);

        // Mode 4 delegates to the dedicated Rgba32Float progressive path tracer + À-Trous SVGF denoiser,
        // reusing this pass's exact BLAS/TLAS and geometry/instance buffers.
        if mode_id == 4 {
            gpu.pt_svgf.encode(
                device,
                queue,
                encoder,
                &gpu.tlas,
                &gpu.instance_buf,
                &gpu.vertex_buf,
                &gpu.index_buf,
                gpu.scene_rev,
                cfg,
                &valid_draws,
                lights,
                view_proj,
                prev_view_proj,
                camera_pos,
                sun_dir_to_sun,
                sun_color_intensity,
                has_sun,
                sky_color,
                ambient_color,
                ambient_intensity,
                hdr_color_view,
                pfx_generation,
                gpu.acc_frames,
                gpu.frame_index,
                scene_changed,
                pack_dlss_rr,
                w,
                h,
            );
            return;
        }

        // Ensure per-viewport targets & bind groups match current HDR target generation.
        let need_targets = gpu
            .targets
            .as_ref()
            .is_none_or(|t| t.width != w || t.height != h || t.pfx_generation != pfx_generation);
        if need_targets {
            let make_tex = |label: &str, usage: wgpu::TextureUsages| {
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
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };
            let hdr_copy_tex = make_tex(
                "zulvox-dxr-hdr-copy",
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            );
            let refl_shadow_tex = make_tex(
                "zulvox-dxr-refl-shadow",
                wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
            );
            let gi_shadow_tex = make_tex(
                "zulvox-dxr-gi-shadow",
                wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
            );
            let gi_blur_h_tex = make_tex(
                "zulvox-dxr-gi-blur-h",
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            );
            let pt_history_tex = make_tex(
                "zulvox-dxr-pt-history",
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            );

            let hdr_copy_view = hdr_copy_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let refl_shadow_view =
                refl_shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gi_shadow_view = gi_shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let gi_blur_h_view = gi_blur_h_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let pt_history_view =
                pt_history_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let trace_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-dxr-trace-io-bg"),
                layout: &gpu.trace_io_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(normal_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&hdr_copy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&refl_shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&gi_shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&pt_history_view),
                    },
                ],
            });
            let gi_blur_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-dxr-gi-blur-h-bg"),
                layout: &gpu.gi_blur_h_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&gi_shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(normal_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&gi_blur_h_view),
                    },
                ],
            });
            let apply_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-dxr-apply-io-bg"),
                layout: &gpu.apply_io_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&hdr_copy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&refl_shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&gi_shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(normal_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            gpu.targets = Some(DxrTargets {
                width: w,
                height: h,
                pfx_generation,
                hdr_copy_tex,
                _refl_shadow_tex: refl_shadow_tex,
                gi_shadow_tex,
                gi_blur_h_tex,
                pt_history_tex,
                trace_bg,
                gi_blur_h_bg,
                apply_bg,
            });
            gpu.acc_frames = 1;
        }
        let targets = gpu.targets.as_ref().expect("dxr targets initialized");

        // Upload frame uniforms.
        let mut gpu_lights = [GpuLight::zeroed(); MAX_DXR_LIGHTS];
        let l_count = lights.len().min(MAX_DXR_LIGHTS);
        gpu_lights[..l_count].copy_from_slice(&lights[..l_count]);
        let dxr_flags = [
            mode_id,
            u32::from(cfg.shadows),
            u32::from(cfg.reflections && mode_id >= 2),
            u32::from(cfg.gi && mode_id >= 3),
        ];
        let dxr_params = [
            cfg.max_distance.max(4.0),
            cfg.reflection_max_roughness.clamp(0.05, 1.0),
            cfg.reflection_intensity.clamp(0.0, 4.0),
            cfg.gi_intensity.clamp(0.0, 4.0),
        ];
        let uniforms = DxrUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
            sun_dir_enabled: [
                sun_dir_to_sun.x,
                sun_dir_to_sun.y,
                sun_dir_to_sun.z,
                if has_sun { 1.0 } else { 0.0 },
            ],
            sun_color_intensity,
            ambient_sky: [sky_color[0], sky_color[1], sky_color[2], ambient_intensity],
            ambient_ground: [ambient_color[0], ambient_color[1], ambient_color[2], 0.0],
            dxr_flags,
            dxr_params,
            frame_dims: [w, h, cfg.gi_rays_per_pixel.clamp(1, 16), gpu.frame_index],
            pt_params: [
                cfg.path_trace_bounces.clamp(1, 4),
                gpu.acc_frames,
                l_count as u32,
                u32::from(cfg.denoise),
            ],
            lights: gpu_lights,
        };
        queue.write_buffer(&gpu.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let apply_u = DxrApplyUniforms {
            dxr_flags,
            dxr_params,
            dims: [
                w as f32,
                h as f32,
                if cfg.denoise { 1.0 } else { 0.0 },
                gpu.acc_frames as f32,
            ],
        };
        queue.write_buffer(&gpu.apply_ubo, 0, bytemuck::bytes_of(&apply_u));

        let copy_extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: hdr_color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &targets.hdr_copy_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            copy_extent,
        );

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zulvox-dxr-trace-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&gpu.trace_pipeline);
            cpass.set_bind_group(0, &gpu.scene_bg, &[]);
            cpass.set_bind_group(1, &targets.trace_bg, &[]);
            cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }

        if mode_id == 3 && cfg.gi && cfg.denoise {
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("zulvox-dxr-gi-blur-h-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&gpu.gi_blur_h_pipeline);
                cpass.set_bind_group(0, &targets.gi_blur_h_bg, &[]);
                cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &targets.gi_blur_h_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &targets.gi_shadow_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                copy_extent,
            );
        }

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-dxr-apply-pass"),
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
            rpass.set_pipeline(&gpu.apply_pipeline);
            rpass.set_bind_group(0, &gpu.apply_ubo_bg, &[]);
            rpass.set_bind_group(1, &targets.apply_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        if mode_id == 4 {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: hdr_color_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &targets.pt_history_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                copy_extent,
            );
        }
    }
}

fn create_scene_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    tlas: &wgpu::Tlas,
    instance_buf: &wgpu::Buffer,
    vertex_buf: &wgpu::Buffer,
    index_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("zulvox-dxr-scene-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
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
        ],
    })
}
