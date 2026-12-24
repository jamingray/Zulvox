//! GPU-driven indirect culling, Hi-Z depth pyramid occlusion, and hardware instancing (`v2.3.0`).

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::renderer::DrawUniform;

pub const MAX_GPU_CULL_INSTANCES: usize = 16_384;
pub const MAX_GPU_CULL_BATCHES: usize = 2048;
pub const MAX_GPU_CULL_CLUSTERS: usize = 16_384;
pub const INDIRECT_ARGS_STRIDE: u64 = 20;

/// Per-frame batching, GPU culling, decal, and reflection probe telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderBatchStats {
    pub opaque_items: u32,
    pub draw_calls: u32,
    pub instanced_batches: u32,
    pub indirect_batches: u32,
    pub indirect_cluster_draws: u32,
    pub gpu_cull_active: bool,
    pub hiz_active: bool,
    pub decals_drawn: u32,
    pub probes_active: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuCullUniforms {
    pub frustum_planes: [[f32; 4]; 6],
    pub prev_view_proj: [[f32; 4]; 4],
    /// `x = hiz_w`, `y = hiz_h`, `z = hiz_mips`, `w = hiz_enabled (0/1)`.
    pub hiz_params: [f32; 4],
    /// `x = instance_count`, `y = batch_count`, `z = frustum_cull (0/1)`, `w = 0`.
    pub flags: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuCullInstance {
    pub sphere_center_radius: [f32; 4],
    pub batch_id: u32,
    pub draw_idx: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgsPod {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuClusterUniforms {
    pub frustum_planes: [[f32; 4]; 6],
    pub prev_view_proj: [[f32; 4]; 4],
    /// `xyz = cam_pos`, `w = proj_factor`.
    pub cam_proj: [f32; 4],
    /// `x = lod_bias_mul`, `y = error_threshold_px`, `z = frustum_cull (0/1)`, `w = cluster_count`.
    pub lod_params: [f32; 4],
    /// `x = hiz_w`, `y = hiz_h`, `z = hiz_mips`, `w = hiz_enabled (0/1)`.
    pub hiz_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuClusterInput {
    pub sphere_center_radius: [f32; 4],
    /// `[first_index, index_count, geom_error_bits, 0]` per LOD.
    pub lod0: [u32; 4],
    pub lod1: [u32; 4],
    pub lod2: [u32; 4],
    /// `x = draw_idx`, `y = slot_idx`, `z = 0`, `w = 0`.
    pub meta: [u32; 4],
}

const HIZ_MIP0_WGSL: &str = r#"
@group(0) @binding(0)
var t_depth: texture_depth_2d;
@group(0) @binding(1)
var t_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_mip0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dim = textureDimensions(t_out);
    if (gid.x >= out_dim.x || gid.y >= out_dim.y) {
        return;
    }
    let src_dim = textureDimensions(t_depth);
    let base_x = min((gid.x * src_dim.x) / max(out_dim.x, 1u), src_dim.x - 1u);
    let base_y = min((gid.y * src_dim.y) / max(out_dim.y, 1u), src_dim.y - 1u);
    let x1 = min(base_x + 1u, src_dim.x - 1u);
    let y1 = min(base_y + 1u, src_dim.y - 1u);
    let d00 = textureLoad(t_depth, vec2<u32>(base_x, base_y), 0);
    let d10 = textureLoad(t_depth, vec2<u32>(x1, base_y), 0);
    let d01 = textureLoad(t_depth, vec2<u32>(base_x, y1), 0);
    let d11 = textureLoad(t_depth, vec2<u32>(x1, y1), 0);
    let max_d = max(max(d00, d10), max(d01, d11));
    textureStore(t_out, vec2<u32>(gid.x, gid.y), vec4<f32>(max_d, 0.0, 0.0, 0.0));
}
"#;

const HIZ_DOWN_WGSL: &str = r#"
@group(0) @binding(0)
var t_prev: texture_2d<f32>;
@group(0) @binding(1)
var t_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dim = textureDimensions(t_out);
    if (gid.x >= out_dim.x || gid.y >= out_dim.y) {
        return;
    }
    let src_dim = textureDimensions(t_prev);
    let bx = min(gid.x * 2u, src_dim.x - 1u);
    let by = min(gid.y * 2u, src_dim.y - 1u);
    let x1 = min(bx + 1u, src_dim.x - 1u);
    let y1 = min(by + 1u, src_dim.y - 1u);
    let d00 = textureLoad(t_prev, vec2<u32>(bx, by), 0).x;
    let d10 = textureLoad(t_prev, vec2<u32>(x1, by), 0).x;
    let d01 = textureLoad(t_prev, vec2<u32>(bx, y1), 0).x;
    let d11 = textureLoad(t_prev, vec2<u32>(x1, y1), 0).x;
    let max_d = max(max(d00, d10), max(d01, d11));
    textureStore(t_out, vec2<u32>(gid.x, gid.y), vec4<f32>(max_d, 0.0, 0.0, 0.0));
}
"#;

const GPU_CULL_INSTANCES_WGSL: &str = r#"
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

struct CullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    prev_view_proj: mat4x4<f32>,
    hiz_params: vec4<f32>,
    flags: vec4<u32>,
}

struct CullInstance {
    sphere_center_radius: vec4<f32>,
    batch_id: u32,
    draw_idx: u32,
    pad0: u32,
    pad1: u32,
}

struct AtomicIndirectArgs {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

@group(0) @binding(0)
var<uniform> cull_u: CullUniforms;
@group(0) @binding(1)
var<storage, read> src_draws: array<DrawUniform>;
@group(0) @binding(2)
var<storage, read> instances: array<CullInstance>;
@group(0) @binding(3)
var<storage, read> batch_bases: array<u32>;
@group(0) @binding(4)
var<storage, read_write> culled_draws: array<DrawUniform>;
@group(0) @binding(5)
var<storage, read_write> indirect_args: array<AtomicIndirectArgs>;
@group(0) @binding(6)
var t_hiz: texture_2d<f32>;

fn sphere_in_frustum(center: vec3<f32>, radius: f32) -> bool {
    for (var i = 0; i < 6; i = i + 1) {
        let p = cull_u.frustum_planes[i];
        let d = dot(p.xyz, center) + p.w;
        if (d < -radius) {
            return false;
        }
    }
    return true;
}

fn hiz_occluded(center: vec3<f32>, radius: f32) -> bool {
    if (cull_u.hiz_params.w < 0.5) {
        return false;
    }
    var min_uv = vec2<f32>(1.0, 1.0);
    var max_uv = vec2<f32>(0.0, 0.0);
    var min_z = 1.0;
    for (var cz = -1; cz <= 1; cz = cz + 2) {
        for (var cy = -1; cy <= 1; cy = cy + 2) {
            for (var cx = -1; cx <= 1; cx = cx + 2) {
                let corner = center + vec3<f32>(f32(cx), f32(cy), f32(cz)) * radius;
                let clip = cull_u.prev_view_proj * vec4<f32>(corner, 1.0);
                if (clip.w <= 1e-4) {
                    return false;
                }
                let ndc = clip.xyz / clip.w;
                if (ndc.z < 0.0 || ndc.z > 1.0) {
                    return false;
                }
                let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                min_uv = min(min_uv, uv);
                max_uv = max(max_uv, uv);
                min_z = min(min_z, ndc.z);
            }
        }
    }
    min_uv = clamp(min_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    max_uv = clamp(max_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let hiz_dim = vec2<f32>(cull_u.hiz_params.x, cull_u.hiz_params.y);
    let span_px = max((max_uv.x - min_uv.x) * hiz_dim.x, (max_uv.y - min_uv.y) * hiz_dim.y);
    let max_mip = max(i32(cull_u.hiz_params.z) - 1, 0);
    let mip = clamp(i32(ceil(log2(max(span_px, 1.0)))), 0, max_mip);
    let mip_w = max(i32(cull_u.hiz_params.x) >> u32(mip), 1);
    let mip_h = max(i32(cull_u.hiz_params.y) >> u32(mip), 1);
    let c0 = vec2<i32>(clamp(i32(min_uv.x * f32(mip_w)), 0, mip_w - 1), clamp(i32(min_uv.y * f32(mip_h)), 0, mip_h - 1));
    let c1 = vec2<i32>(clamp(i32(max_uv.x * f32(mip_w)), 0, mip_w - 1), clamp(i32(max_uv.y * f32(mip_h)), 0, mip_h - 1));
    let d00 = textureLoad(t_hiz, vec2<i32>(c0.x, c0.y), mip).x;
    let d10 = textureLoad(t_hiz, vec2<i32>(c1.x, c0.y), mip).x;
    let d01 = textureLoad(t_hiz, vec2<i32>(c0.x, c1.y), mip).x;
    let d11 = textureLoad(t_hiz, vec2<i32>(c1.x, c1.y), mip).x;
    let max_depth = max(max(d00, d10), max(d01, d11));
    return min_z > max_depth + 0.0025;
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_instances(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= cull_u.flags.x) {
        return;
    }
    let inst = instances[idx];
    let center = inst.sphere_center_radius.xyz;
    let radius = inst.sphere_center_radius.w;
    if (cull_u.flags.z != 0u && radius > 0.0 && !sphere_in_frustum(center, radius)) {
        return;
    }
    if (radius > 0.0 && hiz_occluded(center, radius)) {
        return;
    }
    let base = batch_bases[inst.batch_id];
    let local_slot = atomicAdd(&indirect_args[inst.batch_id].instance_count, 1u);
    culled_draws[base + local_slot] = src_draws[inst.draw_idx];
}
"#;

const GPU_CULL_CLUSTERS_WGSL: &str = r#"
struct ClusterUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    prev_view_proj: mat4x4<f32>,
    cam_proj: vec4<f32>,
    lod_params: vec4<f32>,
    hiz_params: vec4<f32>,
}

struct ClusterInput {
    sphere_center_radius: vec4<f32>,
    lod0: vec4<u32>,
    lod1: vec4<u32>,
    lod2: vec4<u32>,
    draw_slot: vec4<u32>,
}

struct IndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

@group(0) @binding(0)
var<uniform> cu: ClusterUniforms;
@group(0) @binding(1)
var<storage, read> clusters: array<ClusterInput>;
@group(0) @binding(2)
var<storage, read_write> out_args: array<IndirectArgs>;
@group(0) @binding(3)
var t_hiz: texture_2d<f32>;

fn cluster_in_frustum(center: vec3<f32>, radius: f32) -> bool {
    for (var i = 0; i < 6; i = i + 1) {
        let p = cu.frustum_planes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u32(cu.lod_params.w)) {
        return;
    }
    let c = clusters[idx];
    let center = c.sphere_center_radius.xyz;
    let radius = c.sphere_center_radius.w;
    let slot = c.draw_slot.y;

    if (cu.lod_params.z > 0.5 && !cluster_in_frustum(center, radius)) {
        out_args[slot] = IndirectArgs(0u, 0u, 0u, 0i, c.draw_slot.x);
        return;
    }
    let eff_dist = max(length(center - cu.cam_proj.xyz) - radius, 0.1);
    let proj_factor = cu.cam_proj.w;
    let bias_mul = cu.lod_params.x;
    let threshold = cu.lod_params.y;

    let err2 = bitcast<f32>(c.lod2.z);
    let err1 = bitcast<f32>(c.lod1.z);
    var chosen = c.lod0;
    if ((err2 / eff_dist) * proj_factor * bias_mul <= threshold) {
        chosen = c.lod2;
    } else if ((err1 / eff_dist) * proj_factor * bias_mul <= threshold) {
        chosen = c.lod1;
    }
    let ic = chosen.y;
    out_args[slot] = IndirectArgs(ic, select(0u, 1u, ic > 0u), chosen.x, 0i, c.draw_slot.x);
}
"#;

/// Contiguous static `(mesh, material)` instanced batch descriptor.
#[derive(Debug, Clone)]
pub struct InstancedBatch {
    pub mesh_key: String,
    pub material_key_idx: usize,
    pub base_instance: u32,
    pub count: u32,
    pub double_sided: bool,
    pub custom_shader_key: Option<String>,
    pub index_count: u32,
}

fn pow2_le(v: u32) -> u32 {
    let clamped = v.clamp(16, 1024);
    let mut p = 16u32;
    while p * 2 <= clamped {
        p *= 2;
    }
    p
}

pub struct GpuCullPass {
    hiz_mip0_pipeline: wgpu::ComputePipeline,
    hiz_mip0_bgl: wgpu::BindGroupLayout,
    hiz_down_pipeline: wgpu::ComputePipeline,
    hiz_down_bgl: wgpu::BindGroupLayout,
    hiz_tex: wgpu::Texture,
    hiz_full_view: wgpu::TextureView,
    hiz_mip_views: Vec<wgpu::TextureView>,
    hiz_size: (u32, u32),
    hiz_mips: u32,
    pub hiz_valid: bool,

    inst_pipeline: wgpu::ComputePipeline,
    inst_bgl: wgpu::BindGroupLayout,
    inst_uniform_buf: wgpu::Buffer,
    inst_buf: wgpu::Buffer,
    batch_base_buf: wgpu::Buffer,
    pub culled_draws_buf: wgpu::Buffer,
    pub culled_draws_bg: wgpu::BindGroup,
    pub indirect_buf: wgpu::Buffer,
    inst_capacity: usize,
    draws_capacity: usize,
    batch_capacity: usize,

    cluster_pipeline: wgpu::ComputePipeline,
    cluster_bgl: wgpu::BindGroupLayout,
    cluster_uniform_buf: wgpu::Buffer,
    cluster_input_buf: wgpu::Buffer,
    pub cluster_indirect_buf: wgpu::Buffer,
    cluster_capacity: usize,
}

impl GpuCullPass {
    pub fn new(device: &wgpu::Device, draws_bgl: &wgpu::BindGroupLayout) -> Self {
        let hiz_mip0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-hiz-mip0-bgl"),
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
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let hiz_mip0_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-hiz-mip0-shader"),
            source: wgpu::ShaderSource::Wgsl(HIZ_MIP0_WGSL.into()),
        });
        let hiz_mip0_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-hiz-mip0-layout"),
            bind_group_layouts: &[Some(&hiz_mip0_bgl)],
            immediate_size: 0,
        });
        let hiz_mip0_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-hiz-mip0-pipeline"),
            layout: Some(&hiz_mip0_layout),
            module: &hiz_mip0_shader,
            entry_point: Some("cs_hiz_mip0"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let hiz_down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-hiz-down-bgl"),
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
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let hiz_down_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-hiz-down-shader"),
            source: wgpu::ShaderSource::Wgsl(HIZ_DOWN_WGSL.into()),
        });
        let hiz_down_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-hiz-down-layout"),
            bind_group_layouts: &[Some(&hiz_down_bgl)],
            immediate_size: 0,
        });
        let hiz_down_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-hiz-down-pipeline"),
            layout: Some(&hiz_down_layout),
            module: &hiz_down_shader,
            entry_point: Some("cs_hiz_down"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let (hiz_tex, hiz_full_view, hiz_mip_views, hiz_size, hiz_mips) =
            Self::create_hiz_texture(device, 256, 256);

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let inst_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-gpu-cull-inst-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<GpuCullUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                ro_storage(1),
                ro_storage(2),
                ro_storage(3),
                rw_storage(4),
                rw_storage(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let inst_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-gpu-cull-inst-shader"),
            source: wgpu::ShaderSource::Wgsl(GPU_CULL_INSTANCES_WGSL.into()),
        });
        let inst_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-gpu-cull-inst-layout"),
            bind_group_layouts: &[Some(&inst_bgl)],
            immediate_size: 0,
        });
        let inst_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-gpu-cull-inst-pipeline"),
            layout: Some(&inst_layout),
            module: &inst_shader,
            entry_point: Some("cs_cull_instances"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let cluster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-gpu-cull-cluster-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<GpuClusterUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                ro_storage(1),
                rw_storage(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let cluster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-gpu-cull-cluster-shader"),
            source: wgpu::ShaderSource::Wgsl(GPU_CULL_CLUSTERS_WGSL.into()),
        });
        let cluster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-gpu-cull-cluster-layout"),
            bind_group_layouts: &[Some(&cluster_bgl)],
            immediate_size: 0,
        });
        let cluster_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("zulvox-gpu-cull-cluster-pipeline"),
            layout: Some(&cluster_layout),
            module: &cluster_shader,
            entry_point: Some("cs_cull_clusters"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let inst_capacity = 256usize;
        let draws_capacity = 256usize;
        let batch_capacity = 64usize;
        let cluster_capacity = 256usize;

        let inst_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-gpu-cull-u"),
            contents: bytemuck::bytes_of(&GpuCullUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-gpu-cull-instances"),
            size: (inst_capacity * std::mem::size_of::<GpuCullInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let batch_base_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-gpu-cull-batch-bases"),
            size: (batch_capacity * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let culled_draws_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-culled-draws"),
            size: (draws_capacity * std::mem::size_of::<DrawUniform>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let culled_draws_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-culled-draws-bg"),
            layout: draws_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: culled_draws_buf.as_entire_binding(),
            }],
        });
        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-gpu-cull-indirect"),
            size: (batch_capacity as u64) * INDIRECT_ARGS_STRIDE,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cluster_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-gpu-cluster-u"),
            contents: bytemuck::bytes_of(&GpuClusterUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let cluster_input_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-gpu-cluster-inputs"),
            size: (cluster_capacity * std::mem::size_of::<GpuClusterInput>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-gpu-cluster-indirect"),
            size: (cluster_capacity as u64) * INDIRECT_ARGS_STRIDE,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            hiz_mip0_pipeline,
            hiz_mip0_bgl,
            hiz_down_pipeline,
            hiz_down_bgl,
            hiz_tex,
            hiz_full_view,
            hiz_mip_views,
            hiz_size,
            hiz_mips,
            hiz_valid: false,
            inst_pipeline,
            inst_bgl,
            inst_uniform_buf,
            inst_buf,
            batch_base_buf,
            culled_draws_buf,
            culled_draws_bg,
            indirect_buf,
            inst_capacity,
            draws_capacity,
            batch_capacity,
            cluster_pipeline,
            cluster_bgl,
            cluster_uniform_buf,
            cluster_input_buf,
            cluster_indirect_buf,
            cluster_capacity,
        }
    }

    fn create_hiz_texture(
        device: &wgpu::Device,
        w: u32,
        h: u32,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        Vec<wgpu::TextureView>,
        (u32, u32),
        u32,
    ) {
        let hw = pow2_le(w);
        let hh = pow2_le(h);
        let mips = ((hw.min(hh)) as f32).log2().floor() as u32;
        let mips = mips.clamp(1, 8);
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-hiz-pyramid"),
            size: wgpu::Extent3d {
                width: hw,
                height: hh,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let full = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mip_views: Vec<wgpu::TextureView> = (0..mips)
            .map(|m| {
                tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("zulvox-hiz-mip-view"),
                    base_mip_level: m,
                    mip_level_count: Some(1),
                    ..wgpu::TextureViewDescriptor::default()
                })
            })
            .collect();
        (tex, full, mip_views, (hw, hh), mips)
    }

    fn ensure_hiz_size(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let target_dims = (pow2_le(w), pow2_le(h));
        if target_dims != self.hiz_size {
            let (tex, full, views, sz, mips) = Self::create_hiz_texture(device, w, h);
            self.hiz_tex = tex;
            self.hiz_full_view = full;
            self.hiz_mip_views = views;
            self.hiz_size = sz;
            self.hiz_mips = mips;
            self.hiz_valid = false;
        }
    }

    pub fn ensure_capacities(
        &mut self,
        device: &wgpu::Device,
        draws_bgl: &wgpu::BindGroupLayout,
        instances: usize,
        draws: usize,
        batches: usize,
    ) {
        if instances > self.inst_capacity {
            let cap = instances.next_power_of_two().max(instances);
            self.inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-gpu-cull-instances"),
                size: (cap * std::mem::size_of::<GpuCullInstance>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.inst_capacity = cap;
        }
        if draws > self.draws_capacity {
            let cap = draws.next_power_of_two().max(draws);
            self.culled_draws_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-culled-draws"),
                size: (cap * std::mem::size_of::<DrawUniform>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.culled_draws_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-culled-draws-bg"),
                layout: draws_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.culled_draws_buf.as_entire_binding(),
                }],
            });
            self.draws_capacity = cap;
        }
        if batches > self.batch_capacity {
            let cap = batches.next_power_of_two().max(batches);
            self.batch_base_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-gpu-cull-batch-bases"),
                size: (cap * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-gpu-cull-indirect"),
                size: (cap as u64) * INDIRECT_ARGS_STRIDE,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.batch_capacity = cap;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_instance_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        draws_bgl: &wgpu::BindGroupLayout,
        src_draws_buf: &wgpu::Buffer,
        frustum_planes: [[f32; 4]; 6],
        prev_view_proj: Mat4,
        frustum_cull: bool,
        use_hiz: bool,
        instances: &[GpuCullInstance],
        batch_bases: &[u32],
        init_args: &[DrawIndexedIndirectArgsPod],
    ) {
        if instances.is_empty() || init_args.is_empty() {
            return;
        }
        let total_draws = instances.len();
        self.ensure_capacities(
            device,
            draws_bgl,
            instances.len(),
            total_draws,
            init_args.len(),
        );
        let hiz_on = use_hiz && self.hiz_valid;
        let u = GpuCullUniforms {
            frustum_planes,
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            hiz_params: [
                self.hiz_size.0 as f32,
                self.hiz_size.1 as f32,
                self.hiz_mips as f32,
                if hiz_on { 1.0 } else { 0.0 },
            ],
            flags: [
                instances.len() as u32,
                init_args.len() as u32,
                u32::from(frustum_cull),
                0,
            ],
        };
        queue.write_buffer(&self.inst_uniform_buf, 0, bytemuck::bytes_of(&u));
        queue.write_buffer(&self.inst_buf, 0, bytemuck::cast_slice(instances));
        queue.write_buffer(&self.batch_base_buf, 0, bytemuck::cast_slice(batch_bases));
        queue.write_buffer(&self.indirect_buf, 0, bytemuck::cast_slice(init_args));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-gpu-cull-inst-bg"),
            layout: &self.inst_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.inst_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_draws_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.batch_base_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.culled_draws_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_full_view),
                },
            ],
        });
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("zulvox-gpu-cull-instances"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.inst_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups((instances.len() as u32).div_ceil(64), 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_cluster_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frustum_planes: [[f32; 4]; 6],
        prev_view_proj: Mat4,
        cam_pos: Vec3,
        proj_factor: f32,
        lod_bias_mul: f32,
        error_threshold_px: f32,
        frustum_cull: bool,
        inputs: &[GpuClusterInput],
    ) {
        if inputs.is_empty() {
            return;
        }
        if inputs.len() > self.cluster_capacity {
            let cap = inputs.len().next_power_of_two().max(inputs.len());
            self.cluster_input_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-gpu-cluster-inputs"),
                size: (cap * std::mem::size_of::<GpuClusterInput>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.cluster_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-gpu-cluster-indirect"),
                size: (cap as u64) * INDIRECT_ARGS_STRIDE,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.cluster_capacity = cap;
        }
        let u = GpuClusterUniforms {
            frustum_planes,
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            cam_proj: [cam_pos.x, cam_pos.y, cam_pos.z, proj_factor],
            lod_params: [
                lod_bias_mul,
                error_threshold_px,
                if frustum_cull { 1.0 } else { 0.0 },
                inputs.len() as f32,
            ],
            hiz_params: [
                self.hiz_size.0 as f32,
                self.hiz_size.1 as f32,
                self.hiz_mips as f32,
                if self.hiz_valid { 1.0 } else { 0.0 },
            ],
        };
        queue.write_buffer(&self.cluster_uniform_buf, 0, bytemuck::bytes_of(&u));
        queue.write_buffer(&self.cluster_input_buf, 0, bytemuck::cast_slice(inputs));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-gpu-cull-cluster-bg"),
            layout: &self.cluster_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.cluster_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.cluster_input_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.cluster_indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_full_view),
                },
            ],
        });
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("zulvox-gpu-cull-clusters"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.cluster_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups((inputs.len() as u32).div_ceil(64), 1, 1);
    }

    /// Rebuilds the Hi-Z depth pyramid from the completed scene depth attachment.
    pub fn encode_hiz_build(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) {
        self.ensure_hiz_size(device, width, height);
        let (hw, hh) = self.hiz_size;

        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-hiz-mip0-bg"),
            layout: &self.hiz_mip0_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_mip_views[0]),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zulvox-hiz-mip0"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.hiz_mip0_pipeline);
            cpass.set_bind_group(0, &bg0, &[]);
            cpass.dispatch_workgroups(hw.div_ceil(8), hh.div_ceil(8), 1);
        }

        for m in 1..self.hiz_mips as usize {
            let mw = (hw >> m).max(1);
            let mh = (hh >> m).max(1);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-hiz-down-bg"),
                layout: &self.hiz_down_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&self.hiz_mip_views[m - 1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.hiz_mip_views[m]),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("zulvox-hiz-down"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.hiz_down_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
        }
        self.hiz_valid = true;
    }
}
