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

pub const DXR_TEX_SIZE: u32 = 512;
const DXR_TEX_INIT_LAYERS: u32 = 32;
const DXR_TEX_MAX_LAYERS: u32 = 256;

/// Input descriptor for one opaque 3D mesh instance (static or skinned) to include in the TLAS.
pub struct DxrMeshDraw<'a> {
    pub mesh_key: &'a str,
    pub vb: &'a wgpu::Buffer,
    pub ib: &'a wgpu::Buffer,
    pub positions: &'a [[f32; 3]],
    pub normals: &'a [[f32; 3]],
    pub uvs: &'a [[f32; 2]],
    pub colors: &'a [[f32; 4]],
    pub indices: &'a [u32],
    pub first_index: u32,
    pub index_count: u32,
    pub is_dynamic: bool,
    pub model: Mat4,
    pub normal_mat: Mat4,
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub albedo_tex_key: Option<&'a str>,
    pub mr_tex_key: Option<&'a str>,
    pub emissive_tex_key: Option<&'a str>,
    pub is_custom_shader: bool,
    pub alpha_mode: u8,
    pub alpha_cutoff: f32,
    pub has_emissive_map: bool,
    pub emissive_coverage: f32,
    pub emissive_mean_rgb: [f32; 3],
}

/// GPU 512x512 RGBA8 `texture_2d_array` bank shared by DXR hybrid & path-tracing shaders.
struct DxrTextureBank {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    capacity: u32,
    next_layer: u32,
    key_to_layer: HashMap<String, u32>,
    generation: u64,
}

impl DxrTextureBank {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let tex = Self::create_array_tex(device, DXR_TEX_INIT_LAYERS);
        let view = Self::create_array_view(&tex, DXR_TEX_INIT_LAYERS);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-dxr-tex-bank-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let bank = Self {
            tex,
            view,
            sampler,
            capacity: DXR_TEX_INIT_LAYERS,
            next_layer: 3,
            key_to_layer: HashMap::new(),
            generation: 1,
        };
        let px_count = (DXR_TEX_SIZE * DXR_TEX_SIZE) as usize;
        let white = [255u8, 255, 255, 255].repeat(px_count);
        let black = [0u8, 0, 0, 255].repeat(px_count);
        let flat_n = [128u8, 128, 255, 255].repeat(px_count);
        Self::write_layer(queue, &bank.tex, 0, &white);
        Self::write_layer(queue, &bank.tex, 1, &black);
        Self::write_layer(queue, &bank.tex, 2, &flat_n);
        bank
    }

    fn create_array_tex(device: &wgpu::Device, layers: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-dxr-tex-bank"),
            size: wgpu::Extent3d {
                width: DXR_TEX_SIZE,
                height: DXR_TEX_SIZE,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        })
    }

    fn create_array_view(tex: &wgpu::Texture, layers: u32) -> wgpu::TextureView {
        tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("zulvox-dxr-tex-bank-view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(layers),
            ..Default::default()
        })
    }

    fn write_layer(queue: &wgpu::Queue, tex: &wgpu::Texture, layer: u32, rgba_512: &[u8]) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            rgba_512,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(DXR_TEX_SIZE * 4),
                rows_per_image: Some(DXR_TEX_SIZE),
            },
            wgpu::Extent3d {
                width: DXR_TEX_SIZE,
                height: DXR_TEX_SIZE,
                depth_or_array_layers: 1,
            },
        );
    }

    fn ensure_layer<'t>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        key: &str,
        fallback_layer: u32,
        tex_lookup: &dyn Fn(&str) -> Option<&'t [u8]>,
    ) -> u32 {
        if let Some(&layer) = self.key_to_layer.get(key) {
            return layer;
        }
        let Some(rgba_512) = tex_lookup(key) else {
            return fallback_layer;
        };
        if rgba_512.len() != (DXR_TEX_SIZE * DXR_TEX_SIZE * 4) as usize {
            return fallback_layer;
        }
        if self.next_layer >= self.capacity {
            if self.capacity >= DXR_TEX_MAX_LAYERS {
                return fallback_layer;
            }
            let new_cap = (self.capacity * 2).min(DXR_TEX_MAX_LAYERS);
            let new_tex = Self::create_array_tex(device, new_cap);
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &new_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: DXR_TEX_SIZE,
                    height: DXR_TEX_SIZE,
                    depth_or_array_layers: self.capacity,
                },
            );
            self.view = Self::create_array_view(&new_tex, new_cap);
            self.tex = new_tex;
            self.capacity = new_cap;
            self.generation = self.generation.wrapping_add(1).max(1);
        }
        let layer = self.next_layer;
        self.next_layer += 1;
        Self::write_layer(queue, &self.tex, layer, rgba_512);
        self.key_to_layer.insert(key.to_string(), layer);
        layer
    }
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
    mesh_info: [u32; 4],   // [vertex_offset, index_offset, tri_count, cutoff_u16]
    tex_indices: [u32; 4], // [albedo_layer, mr_layer, emissive_layer, flags(1=alb,2=mr,4=em,8=custom,16=mask)]
}

const _: () = assert!(std::mem::size_of::<DxrInstanceMeta>() == 112);

#[inline]
pub(crate) fn pack_dxr_alpha_mask(alpha_mode: u8, alpha_cutoff: f32) -> (u32, u32) {
    let flag_bit = if alpha_mode == 1 { 16u32 } else { 0u32 };
    let cutoff_q = (alpha_cutoff.clamp(0.0, 1.0) * 65535.0).round() as u32;
    (flag_bit, cutoff_q)
}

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
    tex_indices: vec4<u32>,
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

@group(2) @binding(0)
var t_tex_bank: texture_2d_array<f32>;
@group(2) @binding(1)
var s_tex_bank: sampler;
@group(2) @binding(2)
var t_ibl_prefilter: texture_cube<f32>;
@group(2) @binding(3)
var s_ibl: sampler;
@group(2) @binding(4)
var t_hdr_bank: texture_2d<f32>;

const PI: f32 = 3.14159265359;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3<f32>(0.0)) + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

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

fn env_radiance(dir: vec3<f32>) -> vec3<f32> {
    if (u.ambient_ground.w > 0.5) {
        let d = normalize(dir);
        let ibl_c = textureSampleLevel(t_ibl_prefilter, s_ibl, d, 0.0).rgb;
        return sanitize_hdr(ibl_c);
    }
    return sky_radiance(dir);
}

fn sample_ggx_half(n: vec3<f32>, roughness: f32, u1: f32, u2: f32) -> vec3<f32> {
    let a = max(roughness * roughness, 0.0025);
    let a2 = a * a;
    let phi = 6.283185307 * u2;
    let cos_t = sqrt(clamp((1.0 - u1) / max(1.0 + (a2 - 1.0) * u1, 1e-4), 0.0, 1.0));
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let b = build_basis(n);
    return normalize(b[0] * (sin_t * cos(phi)) + b[1] * (sin_t * sin(phi)) + b[2] * cos_t);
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
    surf.emissive = sanitize_hdr(emissive);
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

fn shade_hit_gi(surf: HitSurface, view_dir: vec3<f32>) -> vec3<f32> {
    let direct = eval_direct_lights(surf, view_dir, false);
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
                let direct = eval_direct_lights(surf, -rd, b == 0u);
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
    let ray_origin = world_pos + n * max(0.03, cam_dist * 0.002);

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
        if (roughness <= 0.04) {
            var rq_r: ray_query;
            rayQueryInitialize(
                &rq_r,
                tlas,
                RayDesc(0u, 0xFFu, 0.01, max_dist, ray_origin, mirror),
            );
            while (rayQueryProceed(&rq_r)) {
                let cand = rayQueryGetCandidateIntersection(&rq_r);
                if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE
                    && candidate_alpha_pass(cand.instance_custom_data, cand.primitive_index, cand.barycentrics)) {
                    rayQueryConfirmIntersection(&rq_r);
                }
            }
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
                refl_rgb = env_radiance(mirror);
            }
        } else {
            let ign_r = fract(52.9829189 * fract(dot(vec2<f32>(f32(gid.x) + 11.0, f32(gid.y) + 23.0), vec2<f32>(0.06711056, 0.00583715))));
            var r_acc = vec3<f32>(0.0);
            for (var s = 0u; s < 4u; s = s + 1u) {
                let u1 = clamp((f32(s) + fract(ign + f32(s) * 0.75487767)) * 0.25, 0.001, 0.999);
                let u2 = fract(ign_r + f32(s) * 0.61803398875);
                let h_vec = sample_ggx_half(n, roughness, u1, u2);
                var r_dir = reflect(-v_vec, h_vec);
                if (dot(r_dir, n) <= 0.01) {
                    r_dir = mirror;
                }
                var rq_r: ray_query;
                rayQueryInitialize(
                    &rq_r,
                    tlas,
                    RayDesc(0u, 0xFFu, 0.01, max_dist, ray_origin, r_dir),
                );
                while (rayQueryProceed(&rq_r)) {
                    let cand = rayQueryGetCandidateIntersection(&rq_r);
                    if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE
                        && candidate_alpha_pass(cand.instance_custom_data, cand.primitive_index, cand.barycentrics)) {
                        rayQueryConfirmIntersection(&rq_r);
                    }
                }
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
                    sample_r = shade_hit_gi(surf_r, -r_dir);
                } else {
                    sample_r = env_radiance(r_dir);
                }
                r_acc = r_acc + min(sanitize_hdr(sample_r), vec3<f32>(4.0));
            }
            refl_rgb = r_acc * 0.25;
        }

        let ndv = max(dot(n, v_vec), 0.0);
        let f0 = mix(0.04, 0.92, metallic);
        let fresnel = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
        let rough_fade = smoothstep(refl_max_rough, max(refl_max_rough * 0.25, 0.01), roughness);
        refl_w = clamp(fresnel * rough_fade, 0.0, 0.95);
    }

    // 3. Hardware DXR Multi-Ray Stratified Jittered Cosine Hemisphere GI (mode 3).
    var gi_rgb = vec3<f32>(0.0);
    if (mode == 3u && gi_on) {
        let ign2 = fract(52.9829189 * fract(dot(vec2<f32>(f32(gid.x) + 17.0, f32(gid.y) + 31.0), vec2<f32>(0.06711056, 0.00583715))));
        let gi_rays = clamp(u.frame_dims.z * 2u, 4u, 8u);
        var gi_acc = vec3<f32>(0.0);
        for (var r = 0u; r < 8u; r = r + 1u) {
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
                RayDesc(0u, 0xFFu, 0.015, max_dist * 0.5, ray_origin, g_dir),
            );
            while (rayQueryProceed(&rq_g)) {
                let cand = rayQueryGetCandidateIntersection(&rq_g);
                if (cand.kind == RAY_QUERY_INTERSECTION_TRIANGLE
                    && candidate_alpha_pass(cand.instance_custom_data, cand.primitive_index, cand.barycentrics)) {
                    rayQueryConfirmIntersection(&rq_g);
                }
            }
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
                hit_rad = shade_hit_gi(surf_g, -g_dir);
            } else {
                hit_rad = env_radiance(g_dir);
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
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    dxr_flags: vec4<u32>,  // [mode, shadows_on, refl_on, gi_on]
    dxr_params: vec4<f32>, // [max_dist, refl_max_rough, refl_intensity, gi_intensity]
    dims: vec4<f32>,       // [w, h, denoise, acc_frames]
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
@group(1) @binding(5)
var t_albedo_metal: texture_2d<f32>;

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

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32, inv_vp: mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let wp = inv_vp * ndc;
    let inv_w = select(1.0, 1.0 / wp.w, abs(wp.w) > 1e-6);
    return wp.xyz * inv_w;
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

    let am_dim = vec2<i32>(textureDimensions(t_albedo_metal));
    let has_gbuf_am = am_dim.x > 1 || am_dim.y > 1;
    let am_coord = clamp(coord, vec2<i32>(0), max(am_dim - vec2<i32>(1), vec2<i32>(0)));
    let am = textureLoad(t_albedo_metal, am_coord, 0);
    let alb = clamp(am.rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    let denoise = u.dims.z > 0.5;
    let c_n = oct_decode(nr.xy);
    let c_rough = clamp(nr.b, 0.04, 1.0);
    let c_metallic = clamp(select(nr.a, max(nr.a, am.a), has_gbuf_am), 0.0, 1.0);
    let c_refl = textureLoad(t_refl_shadow, coord, 0);
    let c_gi = textureLoad(t_gi_shadow, coord, 0);

    var refl_rgb = sanitize(c_refl.rgb);
    var gi_rgb = sanitize(c_gi.rgb);

    // Vertical dense stride-1 bilateral pass (13-tap) following cs_dxr_gi_blur_h.
    if (denoise && mode == 3u && u.dxr_flags.w != 0u) {
        var gi_acc = vec3<f32>(0.0);
        var wsum = 0.0;
        let depth_denom = clamp((1.0 - c_depth) * 0.15, 0.0004, 0.025);
        for (var oy = -6; oy <= 6; oy = oy + 1) {
            let sc = clamp(coord + vec2<i32>(0, oy), vec2<i32>(0), dim_i - vec2<i32>(1));
            let snr = textureLoad(t_normal_rough, sc, 0);
            if (snr.b < 0.0) {
                continue;
            }
            let sd = textureLoad(t_depth, sc, 0);
            let sn = oct_decode(snr.xy);
            let nw = pow(max(dot(c_n, sn), 0.0), 16.0);
            let dw = exp(-abs(sd - c_depth) / depth_denom);
            let sw = exp(-f32(oy * oy) * 0.06);
            let w = nw * dw * sw;
            gi_acc = gi_acc + sanitize(textureLoad(t_gi_shadow, sc, 0).rgb) * w;
            wsum = wsum + w;
        }
        if (wsum > 1e-4) {
            gi_rgb = gi_acc / wsum;
        }
    }

    // Edge-preserving bilateral reflection denoise (keep true mirrors <= 0.04 crisp,
    // use narrow 3x3 stride-1 for glossy 0.04..0.14, and dense 5x5 stride-1 above 0.14 to avoid parity stipple).
    if (denoise && mode >= 2u && u.dxr_flags.z != 0u && c_rough > 0.04) {
        var r_acc = vec3<f32>(0.0);
        var rwsum = 0.0;
        let r_depth_denom = clamp((1.0 - c_depth) * 0.15, 0.0004, 0.025);
        let radius = select(2, 1, c_rough <= 0.14);
        let gloss_t = clamp((c_rough - 0.04) / 0.10, 0.0, 1.0);
        let spatial_k = select(0.18, mix(0.95, 0.35, gloss_t), c_rough <= 0.14);
        let rough_sigma = max(0.05 + c_rough * 0.25, 0.04);
        for (var oy = -2; oy <= 2; oy = oy + 1) {
            if (abs(oy) > radius) {
                continue;
            }
            for (var ox = -2; ox <= 2; ox = ox + 1) {
                if (abs(ox) > radius) {
                    continue;
                }
                let sc = clamp(coord + vec2<i32>(ox, oy), vec2<i32>(0), dim_i - vec2<i32>(1));
                let snr = textureLoad(t_normal_rough, sc, 0);
                if (snr.b < 0.0) {
                    continue;
                }
                let sd = textureLoad(t_depth, sc, 0);
                let sn = oct_decode(snr.xy);
                let nw = pow(max(dot(c_n, sn), 0.0), 24.0);
                let dw = exp(-abs(sd - c_depth) / r_depth_denom);
                let rw_sim = exp(-abs(clamp(snr.b, 0.04, 1.0) - c_rough) / rough_sigma);
                let sw = exp(-f32(ox * ox + oy * oy) * spatial_k);
                let w = nw * dw * rw_sim * sw;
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
        let gi_alb = select(vec3<f32>(0.5), alb, has_gbuf_am);
        let gi_diff_w = gi_alb * (1.0 - c_metallic) * (1.0 - emissive_keep * 0.9);
        hdr = hdr + gi_rgb * max(u.dxr_params.w, 0.0) * 0.55 * gi_diff_w;
    }

    if (mode >= 2u && u.dxr_flags.z != 0u) {
        let uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / max(u.dims.xy, vec2<f32>(1.0));
        let world_pos = reconstruct_world_pos(uv, c_depth, u.inv_view_proj);
        let v_vec = normalize(u.camera_pos.xyz - world_pos);
        let ndv = max(dot(c_n, v_vec), 0.0);
        let f0 = mix(vec3<f32>(0.04), alb, c_metallic);
        let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv, 5.0);
        let refl_max_rough = clamp(u.dxr_params.y, 0.05, 1.0);
        let rough_fade = smoothstep(refl_max_rough, max(refl_max_rough * 0.25, 0.01), c_rough);
        let rw = clamp(fresnel * rough_fade * (1.0 - emissive_keep * 0.85), vec3<f32>(0.0), vec3<f32>(0.95));
        hdr = hdr * (vec3<f32>(1.0) - rw) + refl_rgb * max(u.dxr_params.z, 0.0) * rw;
    }

    return vec4<f32>(sanitize(hdr), 1.0);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DxrApplyUniforms {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    dxr_flags: [u32; 4],
    dxr_params: [f32; 4],
    dims: [f32; 4],
}

struct CachedBlas {
    blas: wgpu::Blas,
    size_desc: wgpu::BlasTriangleGeometrySizeDescriptor,
    vertex_offset: u32,
    vertex_count: u32,
    index_offset: u32,
    index_count: u32,
    tri_count: u32,
    is_dynamic: bool,
    is_opaque: bool,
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
    let depth_denom = clamp((1.0 - c_d) * 0.15, 0.0004, 0.025);
    for (var ox = -6; ox <= 6; ox = ox + 1) {
        let sc = clamp(coord + vec2<i32>(ox, 0), vec2<i32>(0), dim_i - vec2<i32>(1));
        let snr = textureLoad(t_normal_rough, sc, 0);
        if (snr.b < 0.0) {
            continue;
        }
        let sd = textureLoad(t_depth, sc, 0);
        let sn = oct_decode(snr.xy);
        let nw = pow(max(dot(c_n, sn), 0.0), 16.0);
        let dw = exp(-abs(sd - c_d) / depth_denom);
        let sw = exp(-f32(ox * ox) * 0.06);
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
    hdr_copy_view: wgpu::TextureView,
    _refl_shadow_tex: wgpu::Texture,
    refl_shadow_view: wgpu::TextureView,
    gi_shadow_tex: wgpu::Texture,
    gi_shadow_view: wgpu::TextureView,
    gi_blur_h_tex: wgpu::Texture,
    pt_history_tex: wgpu::Texture,
    trace_bg: wgpu::BindGroup,
    gi_blur_h_bg: wgpu::BindGroup,
    apply_bg: wgpu::BindGroup,
    apply_has_albedo_metal: bool,
}

struct DxrGpuState {
    trace_pipeline: wgpu::ComputePipeline,
    gi_blur_h_pipeline: wgpu::ComputePipeline,
    apply_pipeline: wgpu::RenderPipeline,
    scene_bgl: wgpu::BindGroupLayout,
    trace_io_bgl: wgpu::BindGroupLayout,
    tex_ibl_bgl: wgpu::BindGroupLayout,
    gi_blur_h_bgl: wgpu::BindGroupLayout,
    apply_io_bgl: wgpu::BindGroupLayout,
    _fallback_albedo_metal_tex: wgpu::Texture,
    fallback_albedo_metal_view: wgpu::TextureView,
    tex_bank: DxrTextureBank,
    cached_tex_ibl_key: (u64, u64, u64),
    cached_tex_ibl_bg: Option<wgpu::BindGroup>,
    uniform_buf: wgpu::Buffer,
    apply_ubo: wgpu::Buffer,
    apply_ubo_bg: wgpu::BindGroup,
    tlas: wgpu::Tlas,
    tlas_capacity: u32,
    tlas_built: bool,
    last_tlas_sig: u64,
    last_meta_sig: u64,
    cached_inst_meta: Vec<DxrInstanceMeta>,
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
    targets_gen: u64,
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

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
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
        let tex_ibl_bgl = create_tex_ibl_bgl(device);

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
                tex_f_entry(5, wgpu::ShaderStages::FRAGMENT),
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
            bind_group_layouts: &[Some(&scene_bgl), Some(&trace_io_bgl), Some(&tex_ibl_bgl)],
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
        let tex_bank = DxrTextureBank::new(device, queue);
        let fallback_albedo_metal_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-dxr-fallback-albedo-metal"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &fallback_albedo_metal_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 0],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let fallback_albedo_metal_view =
            fallback_albedo_metal_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let pt_svgf = PathTracerSvgfPass::new(device, &tex_ibl_bgl);
        Self {
            supported: true,
            gpu: Some(DxrGpuState {
                trace_pipeline,
                gi_blur_h_pipeline,
                apply_pipeline,
                scene_bgl,
                trace_io_bgl,
                tex_ibl_bgl,
                gi_blur_h_bgl,
                apply_io_bgl,
                _fallback_albedo_metal_tex: fallback_albedo_metal_tex,
                fallback_albedo_metal_view,
                tex_bank,
                cached_tex_ibl_key: (0, 0, 0),
                cached_tex_ibl_bg: None,
                uniform_buf,
                apply_ubo,
                apply_ubo_bg,
                tlas,
                tlas_capacity: INITIAL_TLAS_CAPACITY,
                tlas_built: false,
                last_tlas_sig: 0,
                last_meta_sig: 0,
                cached_inst_meta: Vec::new(),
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
                targets_gen: 0,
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

    /// Clears all project-scoped acceleration structures, geometry arrays, and texture bank entries
    /// while preserving built-in fallback texture layers (`0..3`) and the underlying GPU device.
    pub fn reset_scene_caches(&mut self) {
        if let Some(ref mut gpu) = self.gpu {
            gpu.blas_cache.clear();
            gpu.cpu_vertices.clear();
            gpu.cpu_indices.clear();
            gpu.cached_inst_meta.clear();
            gpu.geom_dirty = true;
            gpu.tlas_built = false;
            gpu.last_tlas_sig = 0;
            gpu.last_meta_sig = 0;
            gpu.tex_bank.key_to_layer.clear();
            gpu.tex_bank.next_layer = 3;
            gpu.tex_bank.generation = gpu.tex_bank.generation.wrapping_add(1);
            gpu.cached_tex_ibl_bg = None;
            gpu.acc_frames = 0;
            gpu.last_pt_scene_hash = 0;
            gpu.last_pt_cam_hash = 0;
            gpu.pt_svgf.reset_history();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_trace_and_apply<'t>(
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
        camera_far: f32,
        ocean_level: Option<f32>,
        ibl_prefilter_view: &wgpu::TextureView,
        ibl_sampler: &wgpu::Sampler,
        ibl_generation: u64,
        ibl_enabled: bool,
        ibl_params: [f32; 4],
        fog_color_density: [f32; 4],
        tex_lookup: &dyn Fn(&str) -> Option<&'t [u8]>,
        hdr_color_tex: &wgpu::Texture,
        hdr_color_view: &wgpu::TextureView,
        normal_rough_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        g_albedo_metal_view: Option<&wgpu::TextureView>,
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
            gpu.tlas_built = false;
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
            gpu.last_meta_sig = 0;
            rebuild_scene_bg = true;
        }

        // Ensure BLASes and flat geometry buffers contain every unique mesh; rebuild dynamic skinned meshes every frame.
        let mut keys_to_build: Vec<(String, usize)> = Vec::new();
        for (draw_i, d) in valid_draws.iter().enumerate() {
            let want_non_opaque = d.alpha_mode == 1;
            let need_alloc = match gpu.blas_cache.get(d.mesh_key) {
                None => true,
                Some(c) => {
                    (c.is_opaque && want_non_opaque)
                        || (d.is_dynamic
                            && (c.vertex_count != d.positions.len() as u32
                                || c.index_count != d.indices.len() as u32))
                }
            };
            if need_alloc {
                let idx_cnt = if d.index_count > 0 {
                    d.index_count
                } else {
                    d.indices.len() as u32
                };
                let tri_count = idx_cnt / 3;
                let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: d.positions.len() as u32,
                    index_format: Some(wgpu::IndexFormat::Uint32),
                    index_count: Some(idx_cnt),
                    flags: if want_non_opaque {
                        wgpu::AccelerationStructureGeometryFlags::empty()
                    } else {
                        wgpu::AccelerationStructureGeometryFlags::OPAQUE
                    },
                };
                let blas_flags = if d.is_dynamic {
                    wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
                } else {
                    wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                };
                let blas = device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: Some(d.mesh_key),
                        flags: blas_flags,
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
                    let uv = d.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                    let c = d.colors.get(vi).copied().unwrap_or([1.0; 4]);
                    gpu.cpu_vertices.push(DxrVertex {
                        pos_pad: [p[0], p[1], p[2], uv[0]],
                        normal_pad: [n[0], n[1], n[2], uv[1]],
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
                        vertex_count: d.positions.len() as u32,
                        index_offset: i_off,
                        index_count: d.indices.len() as u32,
                        tri_count,
                        is_dynamic: d.is_dynamic,
                        is_opaque: !want_non_opaque,
                        built: false,
                    },
                );
                keys_to_build.push((d.mesh_key.to_string(), draw_i));
            } else if d.is_dynamic {
                let v_off = gpu.blas_cache[d.mesh_key].vertex_offset as usize;
                for vi in 0..d.positions.len() {
                    let p = d.positions[vi];
                    let n = d.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
                    let uv = d.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
                    let c = d.colors.get(vi).copied().unwrap_or([1.0; 4]);
                    gpu.cpu_vertices[v_off + vi] = DxrVertex {
                        pos_pad: [p[0], p[1], p[2], uv[0]],
                        normal_pad: [n[0], n[1], n[2], uv[1]],
                        color: c,
                    };
                }
                gpu.geom_dirty = true;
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
        for f in ibl_params {
            f.to_bits().hash(&mut scene_hasher);
        }
        for f in fog_color_density {
            f.to_bits().hash(&mut scene_hasher);
        }
        for l in lights {
            for &b in bytemuck::bytes_of(l) {
                b.hash(&mut scene_hasher);
            }
        }
        let mut cam_hasher = DefaultHasher::new();
        for f in view_proj.to_cols_array() {
            f.to_bits().hash(&mut cam_hasher);
        }

        gpu.cached_inst_meta.clear();
        if gpu.cached_inst_meta.capacity() < valid_draws.len() {
            gpu.cached_inst_meta
                .reserve(valid_draws.len() - gpu.cached_inst_meta.len());
        }
        let mut tlas_hasher = DefaultHasher::new();
        valid_draws.len().hash(&mut tlas_hasher);
        let mut meta_hasher = DefaultHasher::new();
        valid_draws.len().hash(&mut meta_hasher);
        let mut cached_xforms: Vec<[f32; 12]> = Vec::new();
        let mut xform_tmp: Vec<[f32; 12]> = Vec::with_capacity(valid_draws.len());

        for (i, d) in valid_draws.iter().enumerate() {
            let mut tex_flags = 0u32;
            let alb_layer = if let Some(k) = d.albedo_tex_key {
                let l = gpu
                    .tex_bank
                    .ensure_layer(device, queue, encoder, k, 0, tex_lookup);
                if l != 0 {
                    tex_flags |= 1;
                }
                l
            } else {
                0
            };
            let mr_layer = if let Some(k) = d.mr_tex_key {
                let l = gpu
                    .tex_bank
                    .ensure_layer(device, queue, encoder, k, 0, tex_lookup);
                if l != 0 {
                    tex_flags |= 2;
                }
                l
            } else {
                0
            };
            let em_layer = if let Some(k) = d.emissive_tex_key {
                let l = gpu
                    .tex_bank
                    .ensure_layer(device, queue, encoder, k, 1, tex_lookup);
                if l != 1 {
                    tex_flags |= 4;
                }
                l
            } else {
                1
            };
            if d.is_custom_shader {
                tex_flags |= 8;
            }
            let (mask_flag, cutoff_q) = pack_dxr_alpha_mask(d.alpha_mode, d.alpha_cutoff);
            tex_flags |= mask_flag;
            let entry = &gpu.blas_cache[d.mesh_key];
            if entry.is_dynamic && !d.positions.is_empty() {
                for s in (0..d.positions.len()).step_by((d.positions.len() / 16).max(1)) {
                    for f in d.positions[s] {
                        f.to_bits().hash(&mut scene_hasher);
                    }
                }
            }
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
                mesh_info: [
                    entry.vertex_offset,
                    entry.index_offset,
                    entry.tri_count,
                    cutoff_q,
                ],
                tex_indices: [alb_layer, mr_layer, em_layer, tex_flags],
            };
            d.mesh_key.hash(&mut tlas_hasher);
            (d.alpha_mode == 1).hash(&mut tlas_hasher);
            i.hash(&mut tlas_hasher);
            for &b in bytemuck::bytes_of(&xform) {
                b.hash(&mut scene_hasher);
                b.hash(&mut tlas_hasher);
            }
            for &b in bytemuck::bytes_of(&meta) {
                b.hash(&mut scene_hasher);
                b.hash(&mut meta_hasher);
            }
            gpu.cached_inst_meta.push(meta);
            xform_tmp.push(xform);
        }

        let tlas_sig = tlas_hasher.finish();
        let meta_sig = meta_hasher.finish();
        let need_meta_upload = rebuild_scene_bg || !gpu.tlas_built || meta_sig != gpu.last_meta_sig;
        if need_meta_upload {
            queue.write_buffer(
                &gpu.instance_buf,
                0,
                bytemuck::cast_slice(&gpu.cached_inst_meta),
            );
            gpu.last_meta_sig = meta_sig;
        }

        let need_tlas_build =
            !keys_to_build.is_empty() || !gpu.tlas_built || tlas_sig != gpu.last_tlas_sig;
        if need_tlas_build {
            std::mem::swap(&mut cached_xforms, &mut xform_tmp);
            for (i, d) in valid_draws.iter().enumerate() {
                let entry = &gpu.blas_cache[d.mesh_key];
                let inst_flags = if d.alpha_mode == 1 {
                    wgpu::AccelerationStructureInstanceFlags::empty()
                } else {
                    wgpu::AccelerationStructureInstanceFlags::FORCE_OPAQUE
                };
                gpu.tlas[i] = Some(wgpu::TlasInstance::new(
                    &entry.blas,
                    cached_xforms[i],
                    (i as u32) & 0x00FF_FFFF,
                    0xFF,
                    0,
                    inst_flags,
                ));
            }
            // Clear any trailing stale slots from previous frames.
            for slot in valid_draws.len()..gpu.tlas_capacity as usize {
                if gpu.tlas[slot].is_some() {
                    gpu.tlas[slot] = None;
                }
            }
            // Build pending BLASes in bounded chunks (<= 8) on the active encoder before building
            // the TLAS so scratch allocations stay small and DX12 barriers/state tracking stay valid.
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
                                first_index: Some(d.first_index),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    }
                })
                .collect();
            for chunk in entries.chunks(8) {
                encoder.build_acceleration_structures(chunk.iter(), std::iter::empty());
            }
            encoder.build_acceleration_structures(std::iter::empty(), std::iter::once(&gpu.tlas));
            gpu.tlas_built = true;
            gpu.last_tlas_sig = tlas_sig;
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

        // Ensure per-viewport targets & bind groups match current HDR target generation (shared by hybrid DXR & PT).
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
            let am_view = g_albedo_metal_view.unwrap_or(&gpu.fallback_albedo_metal_view);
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
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(am_view),
                    },
                ],
            });
            gpu.targets = Some(DxrTargets {
                width: w,
                height: h,
                pfx_generation,
                hdr_copy_tex,
                hdr_copy_view,
                _refl_shadow_tex: refl_shadow_tex,
                refl_shadow_view,
                gi_shadow_tex,
                gi_shadow_view,
                gi_blur_h_tex,
                pt_history_tex,
                trace_bg,
                gi_blur_h_bg,
                apply_bg,
                apply_has_albedo_metal: g_albedo_metal_view.is_some(),
            });
            gpu.targets_gen = gpu.targets_gen.wrapping_add(1).max(1);
            gpu.acc_frames = 1;
        } else if let Some(ref mut t) = gpu.targets
            && t.apply_has_albedo_metal != g_albedo_metal_view.is_some()
        {
            let am_view = g_albedo_metal_view.unwrap_or(&gpu.fallback_albedo_metal_view);
            t.apply_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-dxr-apply-io-bg"),
                layout: &gpu.apply_io_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&t.hdr_copy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&t.refl_shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&t.gi_shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(normal_rough_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(am_view),
                    },
                ],
            });
            t.apply_has_albedo_metal = g_albedo_metal_view.is_some();
        }
        let targets = gpu.targets.as_ref().expect("dxr targets initialized");
        let tex_ibl_key = (gpu.tex_bank.generation, ibl_generation, gpu.targets_gen);
        if gpu.cached_tex_ibl_key != tex_ibl_key || gpu.cached_tex_ibl_bg.is_none() {
            let hdr_copy_view = targets
                .hdr_copy_tex
                .create_view(&wgpu::TextureViewDescriptor::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-dxr-tex-ibl-bg"),
                layout: &gpu.tex_ibl_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&gpu.tex_bank.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&gpu.tex_bank.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(ibl_prefilter_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(ibl_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&hdr_copy_view),
                    },
                ],
            });
            gpu.cached_tex_ibl_key = tex_ibl_key;
            gpu.cached_tex_ibl_bg = Some(bg);
        }
        let tex_ibl_bg = gpu
            .cached_tex_ibl_bg
            .as_ref()
            .expect("tex_ibl_bg initialized");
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

        // Mode 4 delegates to the dedicated Rgba32Float progressive path tracer + À-Trous SVGF denoiser,
        // reusing this pass's exact BLAS/TLAS, geometry/instance buffers, and shared texture/IBL bind group.
        if mode_id == 4 {
            gpu.pt_svgf.encode(
                device,
                queue,
                encoder,
                &gpu.tlas,
                &gpu.instance_buf,
                &gpu.vertex_buf,
                &gpu.index_buf,
                tex_ibl_bg,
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
                camera_far,
                ocean_level,
                ibl_enabled,
                ibl_params,
                fog_color_density,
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
            ambient_ground: [
                ambient_color[0],
                ambient_color[1],
                ambient_color[2],
                if ibl_enabled { 1.0 } else { 0.0 },
            ],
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
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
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

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zulvox-dxr-trace-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&gpu.trace_pipeline);
            cpass.set_bind_group(0, &gpu.scene_bg, &[]);
            cpass.set_bind_group(1, &targets.trace_bg, &[]);
            cpass.set_bind_group(2, tex_ibl_bg, &[]);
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

fn create_tex_ibl_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("zulvox-dxr-tex-ibl-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxr_instance_meta_size_and_alpha_mask_packing() {
        assert_eq!(std::mem::size_of::<DxrInstanceMeta>(), 112);
        assert_eq!(std::mem::size_of::<DxrUniforms>(), 1296);
        assert_eq!(std::mem::size_of::<DxrApplyUniforms>(), 128);
        assert_eq!(pack_dxr_alpha_mask(0, 0.5), (0, 32768));
        assert_eq!(pack_dxr_alpha_mask(1, 0.5), (16, 32768));
        assert_eq!(pack_dxr_alpha_mask(1, 0.0), (16, 0));
        assert_eq!(pack_dxr_alpha_mask(1, 1.5), (16, 65535));
        assert_eq!(pack_dxr_alpha_mask(2, 0.5), (0, 32768));
    }

    #[test]
    fn dxr_wgsl_contracts_and_no_force_opaque() {
        assert!(
            !DXR_TRACE_WGSL.contains("RAY_FLAG_FORCE_OPAQUE"),
            "DXR_TRACE_WGSL must not contain RAY_FLAG_FORCE_OPAQUE"
        );
        assert!(
            DXR_TRACE_WGSL.contains("RAY_FLAG_TERMINATE_ON_FIRST_HIT"),
            "trace_occluded must preserve RAY_FLAG_TERMINATE_ON_FIRST_HIT"
        );
        assert_eq!(
            DXR_TRACE_WGSL.matches("candidate_alpha_pass(").count(),
            6,
            "1 fn definition + 5 rayQueryProceed calls must invoke candidate_alpha_pass"
        );
        assert!(
            !DXR_TRACE_WGSL.contains("* 0.14"),
            "forced 0.14 dielectric sheen floor must be removed"
        );
        assert!(
            DXR_APPLY_WGSL.contains("@group(1) @binding(5)\nvar t_albedo_metal: texture_2d<f32>;"),
            "DXR_APPLY_WGSL must bind t_albedo_metal at @group(1) @binding(5)"
        );
        assert!(
            DXR_APPLY_WGSL.contains("gi_alb * (1.0 - c_metallic)"),
            "DXR_APPLY_WGSL must modulate diffuse GI by albedo * (1.0 - metallic)"
        );
        assert!(
            DXR_APPLY_WGSL.contains("mix(vec3<f32>(0.04), alb, c_metallic)"),
            "DXR_APPLY_WGSL must compute colored metallic F0"
        );
        assert!(
            DXR_APPLY_WGSL.contains("c_rough > 0.04") && DXR_APPLY_WGSL.contains("c_rough <= 0.14"),
            "bilateral reflection denoise must handle 0.04 < c_rough <= 0.14"
        );
    }

    #[test]
    fn dxr_shaders_validate_with_naga_wgpu() {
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
                ("DXR_APPLY_WGSL", DXR_APPLY_WGSL),
                ("DXR_GI_BLUR_H_WGSL", DXR_GI_BLUR_H_WGSL),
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
                    label: Some("zulvox-dxr-trace-test-dev"),
                    required_features: rq_features,
                    required_limits,
                    experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                    ..wgpu::DeviceDescriptor::default()
                }))
            {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("DXR_TRACE_WGSL"),
                    source: wgpu::ShaderSource::Wgsl(DXR_TRACE_WGSL.into()),
                });
                if let Some(err) = pollster::block_on(scope.pop()) {
                    panic!("DXR_TRACE_WGSL WGSL validation failed: {err}");
                }
            }
        }
    }
}
