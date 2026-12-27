use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec2, Vec3};
use image::{ImageBuffer, ImageFormat, Rgba};
use thiserror::Error;
use wgpu::util::DeviceExt;
use zulvox_contract::{
    AlphaMode, AntiAliasingMode, AssetKind, BUILTIN_ASSETS, ColliderShape, Component, DxrConfig,
    GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings, IblConfig, LightKind,
    LowLatencyMode, MaterialDocument, MeshComponent, OceanConfig, PostFxConfig, RayTracingMode,
    RtGiConfig, SceneSpace, ShadowConfig, ShadowQuality, SplitScreenConfig, UiDocument,
    UpscalerMode, UpscalerQuality, VirtualGeometryConfig, VolumetricCloudsConfig,
    compose_custom_pbr_wgsl, pack_shader_params, parse_material_json,
};
use zulvox_query::{
    CameraOverride, FocusEntityAudit, InspectReport, InspectRequest, PixelPick, RenderBackend,
    RenderFrameRequest, RenderedFrame, ToneStats, VisibleEntityMetrics,
};
use zulvox_sim::World;

use crate::asset_cache::{
    AssetCacheKind, AssetCacheStats, AssetResidencyTracker, TypedAssetKey, cache_id_matches_source,
    hash_import_options, is_safe_relative_path as is_safe_cache_rel_path, normalize_asset_source,
};
use crate::camera::{
    ResolvedCamera, interpolate_transform, pixel_ray, project_point, resolve_camera,
    resolve_camera_for_player,
};
use crate::clouds::VolumetricCloudsPass;
use crate::decal::{DecalDrawItem, DecalPass, GpuDecalUniform};
use crate::deferred::{DeferredPass, G_ALBEDO_METAL_FORMAT, MAX_DEFERRED_LIGHTS};
use crate::dxr::{DxrMeshDraw, DxrPass};
use crate::fog_volume::{FogVolumePass, FogVolumeUniforms, GpuFogVolume, MAX_FOG_VOLUMES};
use crate::foliage::{FoliageInstance, foliage_cache_key, generate_foliage_instances};
use crate::geometry::{
    CpuMesh, Vertex3D, build_builtin_mesh, build_sprite_quad_uv, build_tilemap_mesh,
    collider_visual_scale, load_gltf_meshes, parse_hex_color_linear,
};
use crate::gpu_cull::{
    DrawIndexedIndirectArgsPod, GpuClusterInput, GpuCullInstance, GpuCullPass,
    INDIRECT_ARGS_STRIDE, RenderBatchStats,
};
use crate::gpu_particles::GpuParticlesPass;
use crate::ibl::{IBL_MAX_PREFILTER_LOD, IblResources, SkyboxPass};
use crate::ktx2::{
    Ktx2Format, Ktx2Image, decode_ktx2_level0_to_rgba, is_ktx2_bytes, is_ktx2_path, parse_ktx2,
};
use crate::light2d::{
    GpuLight2d, GpuOccluder2d, Light2dPass, MAX_LIGHTS_2D, MAX_OCCLUDERS_2D,
    extract_tilemap_occluders,
};
use crate::lut3d::{
    PostFx2dGradePass, ResolvedPostFxGrade, evaluate_postfx_volumes, identity_lut_3d,
    parse_cube_lut, upload_lut_texture,
};
use crate::nvidia::{NvidiaProbeReport, probe_nvidia, resolve_capabilities_with_bridge};
use crate::ocean::OceanPass;
use crate::outline::{OutlineDrawUniform, OutlinePass};
use crate::postfx::{HDR_COLOR_FORMAT, PostFxPass};
use crate::probes::{ActiveProbeInput, ReflectionProbeManager};
use crate::rtgi::{RtGiPass, VoxelMeshInput};
use crate::shaders::{GLASS_PBR_SHADER_WGSL, ID_DEPTH_SHADER_WGSL, PBR_SHADER_WGSL};
use crate::shadow::{
    SHADOW_LAYER_COUNT, SHADOW_LAYER_CSM_START, SHADOW_LAYER_POINT_START, SHADOW_LAYER_SPOT_START,
    ShadowDraw, ShadowPassSlice, ShadowResources, ShadowUniforms, compute_csm_cascades,
    compute_point_face_view_projs, compute_spot_view_proj,
};
use crate::splitscreen::{
    SplitScreenBlitPass, ViewportRect, build_player_badges_doc, compute_split_viewports,
};
use crate::streaming::{AssetStreamQueue, CompletedTexture, DecodedTexturePayload, StreamingStats};
use crate::streamline::{
    D3D12_STATE_COPY_SOURCE, D3D12_STATE_NON_PIXEL_SRV, D3D12_STATE_RENDER_TARGET,
    SlCameraFrameParams, SlDlssOptions, SlDlssRrInputs, SlDlssSrInputs, SlDlssdOptions,
    SlReflexOptions, StreamlineBridge, StreamlineBridgeStatus,
};
use crate::terrain_splat::{TerrainSplatPass, TerrainSplatUniforms, TerrainSplatVertex};
use crate::ui_pass::UiPass;
use crate::upscaler::{TemporalUpscaler, halton_jitter_ndc};
use crate::virtual_geo::{
    ClusterRange, VirtualGeoStats, VirtualMesh, aabb_in_frustum, build_virtual_mesh,
    coalesce_cluster_ranges, extract_frustum_planes, select_visible_clusters, transform_aabb,
};

const OFFSCREEN_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const LINEAR_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const MAX_LIGHTS: usize = 8;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no compatible GPU adapter found")]
    NoAdapter,
    #[error("failed to acquire GPU device: {0}")]
    Device(String),
    #[error("surface error: {0}")]
    Surface(String),
    #[error("PNG encoding error: {0}")]
    Png(String),
    #[error("buffer map error: {0}")]
    Map(String),
    #[error("invalid render request: {0}")]
    InvalidRequest(String),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuLight {
    pub pos_kind: [f32; 4],
    pub dir_range: [f32; 4],
    pub color_intensity: [f32; 4],
    pub spot_pad: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    camera_fwd: [f32; 4],
    ambient: [f32; 4],
    fog_color_density: [f32; 4],
    light_count_pad: [u32; 4],
    time_params: [f32; 4],
    lights: [GpuLight; MAX_LIGHTS],
    light_view_proj: [[f32; 4]; 4],
    shadow_params: [f32; 4], // x=enabled(0/1), y=bias, z=normal_bias, w=texel_step*softness
    shadow_extra: [f32; 4],  // x=strength, y=shadow_light_index, z=hdr_output(0/1), w=reserved
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct DrawUniform {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    base_color: [f32; 4],
    pbr_flags: [f32; 4],     // x=metallic, y=roughness, z=unlit_2d, w=use_texture
    entity_id_pad: [u32; 4], // x=entity_id, y=receive_shadow(0/1)
    custom_params: [[f32; 4]; 4],
    emissive_factor: [f32; 4], // rgb = linear emissive * strength, w = normal_scale
    map_flags: [f32; 4],       // x=use_normal_map, y=use_mr_map, z=use_emissive_map, w=use_ao_map
}

const _: () = assert!(std::mem::size_of::<FrameUniforms>() == 768);
const _: () = assert!(std::mem::size_of::<DrawUniform>() == 272);

struct FrameSetup {
    uniforms: FrameUniforms,
    all_lights: Vec<GpuLight>,
    shadow_light_idx: u32,
    shadow_uniforms: ShadowUniforms,
    shadow_slices: [ShadowPassSlice; SHADOW_LAYER_COUNT as usize],
    shadow_active_layers: [bool; SHADOW_LAYER_COUNT as usize],
    shadow_active: bool,
    shadow_cfg: ShadowConfig,
    postfx_active: bool,
    postfx_cfg: PostFxConfig,
    deferred_active: bool,
    vg_cfg: Option<VirtualGeometryConfig>,
    gi_cfg: Option<RtGiConfig>,
    clouds_cfg: Option<VolumetricCloudsConfig>,
    ocean_cfg: Option<OceanConfig>,
    dxr_cfg: Option<DxrConfig>,
    ibl_cfg: Option<IblConfig>,
    draw_skybox: bool,
    sky_color: [f32; 3],
    ambient_color: [f32; 3],
    ambient_intensity: f32,
    has_sun: bool,
    sun_dir_to_sun: Vec3,
    sun_color_intensity: [f32; 4],
    time_s: f32,
    fog_color_density: [f32; 4],
    view_proj: Mat4,
    camera_view: Mat4,
    camera_proj: Mat4,
    camera_pos: [f32; 3],
    camera_up: [f32; 3],
    camera_right: [f32; 3],
    camera_fwd: Vec3,
    camera_near: f32,
    camera_far: f32,
    camera_ortho: bool,
    fov_rad: f32,
    upscaler_active: bool,
    apply_jitter: bool,
    jitter_ndc: [f32; 2],
    fxaa_enabled: bool,
    render_w: u32,
    render_h: u32,
}

struct VirtualMeshGpu {
    mesh: VirtualMesh,
    ib: wgpu::Buffer,
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    cpu_positions: Vec<[f32; 3]>,
    cpu_normals: Vec<[f32; 3]>,
    cpu_uvs: Vec<[f32; 2]>,
    cpu_colors: Vec<[f32; 4]>,
    cpu_indices: Vec<u32>,
    local_aabb: Option<([f32; 3], [f32; 3])>,
    virtual_mesh: Option<VirtualMeshGpu>,
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    normal_scale: f32,
    emissive_factor: [f32; 3],
    emissive_strength: f32,
    alpha_mode: u8,
    alpha_cutoff: f32,
    double_sided: bool,
    transmission: f32,
    ior: f32,
    texture_key: Option<String>,
    normal_key: Option<String>,
    mr_key: Option<String>,
    emissive_key: Option<String>,
    ao_key: Option<String>,
}

struct GpuSkinnedMesh {
    asset_key: String,
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    vertex_count: usize,
    index_count: u32,
    indices: Vec<u32>,
    scratch_verts: Vec<Vertex3D>,
}

struct GpuDynamicMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    vertex_capacity: usize,
    index_capacity: usize,
    index_count: u32,
    scratch_verts: Vec<Vertex3D>,
}

enum DrawBuffer {
    Static(String),
    Skinned {
        entity_id: String,
        first_index: u32,
        index_count: u32,
    },
    Vfx,
}

enum MeshAssetRef {
    Static(String),
    StaticMulti(Vec<String>),
    Skinned(String),
}

struct ColorPipelines {
    opaque: wgpu::RenderPipeline,
    opaque_ds: wgpu::RenderPipeline,
    trans: wgpu::RenderPipeline,
    trans_ds: wgpu::RenderPipeline,
    sprite: wgpu::RenderPipeline,
    glass: Option<wgpu::RenderPipeline>,
    glass_ds: Option<wgpu::RenderPipeline>,
}

fn pack_material_pad(
    alpha_mode: u8,
    alpha_cutoff: f32,
    double_sided: bool,
    transmission: f32,
    ior: f32,
) -> (u32, u32) {
    let cutoff_u16 = (alpha_cutoff.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let flags = ((alpha_mode as u32) & 3) | (u32::from(double_sided) << 2);
    let z = (flags << 16) | cutoff_u16;
    let trans_u16 = (transmission.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let ior_u16 = (((ior.clamp(1.0, 3.0) - 1.0) * 0.5).clamp(0.0, 1.0) * 65535.0).round() as u32;
    let w = (ior_u16 << 16) | trans_u16;
    (z, w)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MaterialKey {
    albedo: String,
    normal: String,
    mr: String,
    emissive: String,
    ao: String,
    nearest: bool,
}

impl MaterialKey {
    fn albedo_only(albedo: String, nearest: bool) -> Self {
        Self {
            albedo,
            normal: "__flat_normal".to_string(),
            mr: "__white_linear".to_string(),
            emissive: "__black".to_string(),
            ao: "__white_linear".to_string(),
            nearest,
        }
    }
}

struct GpuTexture {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    mean_linear_rgb: [f32; 3],
    active_luma_fraction: f32,
    rgba_512: Vec<u8>,
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn compute_tex_stats_and_512(
    width: u32,
    height: u32,
    rgba: &[u8],
    srgb: bool,
) -> ([f32; 3], f32, Vec<u8>) {
    const DST: usize = crate::dxr::DXR_TEX_SIZE as usize;
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    if rgba.len() < w * h * 4 {
        return ([1.0, 1.0, 1.0], 1.0, vec![255; DST * DST * 4]);
    }
    let rgba_512 = if w == DST && h == DST {
        rgba[..DST * DST * 4].to_vec()
    } else if w == 1 && h == 1 {
        let px = [rgba[0], rgba[1], rgba[2], rgba[3]];
        px.repeat(DST * DST)
    } else {
        let mut out = vec![0u8; DST * DST * 4];
        let sx_step = w as f32 / DST as f32;
        let sy_step = h as f32 / DST as f32;
        for y in 0..DST {
            let fy = ((y as f32 + 0.5) * sy_step - 0.5).clamp(0.0, (h - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let wy = fy - y0 as f32;
            for x in 0..DST {
                let fx = ((x as f32 + 0.5) * sx_step - 0.5).clamp(0.0, (w - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = fx - x0 as f32;
                let i00 = (y0 * w + x0) * 4;
                let i10 = (y0 * w + x1) * 4;
                let i01 = (y1 * w + x0) * 4;
                let i11 = (y1 * w + x1) * 4;
                let oi = (y * DST + x) * 4;
                for c in 0..4 {
                    let top = rgba[i00 + c] as f32 * (1.0 - wx) + rgba[i10 + c] as f32 * wx;
                    let bot = rgba[i01 + c] as f32 * (1.0 - wx) + rgba[i11 + c] as f32 * wx;
                    out[oi + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    };
    let mut sum = [0.0f64; 3];
    let mut active = 0u64;
    let total = (DST * DST) as u64;
    for px in rgba_512.as_chunks::<4>().0 {
        let (r, g, b) = if srgb {
            (
                srgb_u8_to_linear(px[0]),
                srgb_u8_to_linear(px[1]),
                srgb_u8_to_linear(px[2]),
            )
        } else {
            (
                px[0] as f32 / 255.0,
                px[1] as f32 / 255.0,
                px[2] as f32 / 255.0,
            )
        };
        sum[0] += r as f64;
        sum[1] += g as f64;
        sum[2] += b as f64;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if luma > 0.04 {
            active += 1;
        }
    }
    let inv = 1.0 / total as f64;
    (
        [
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ],
        (active as f64 * inv) as f32,
        rgba_512,
    )
}

struct GpuInstBatch {
    mesh_key: String,
    start_idx: usize,
    count: u32,
    base_instance: u32,
    index_count: u32,
}

struct InstancedCullPlan {
    batches: Vec<GpuInstBatch>,
    batch_of_item: Vec<Option<usize>>,
}

struct DrawItem {
    uniform: DrawUniform,
    buffer: DrawBuffer,
    material_key: MaterialKey,
    custom_shader_key: Option<String>,
    custom_shader_source: Option<String>,
    is_alpha_2d: bool,
    is_unlit_2d: bool,
    is_lit_2d: bool,
    is_translucent_3d: bool,
    double_sided: bool,
    transmission: f32,
    cam_dist_sq: f32,
    cast_shadow: bool,
    sort_key: (i32, i32, String),
    world_aabb: Option<([f32; 3], [f32; 3])>,
    in_camera_frustum: bool,
}

fn compute_local_aabb_from_verts(vertices: &[Vertex3D]) -> Option<([f32; 3], [f32; 3])> {
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    let mut any = false;
    for v in vertices {
        let p = Vec3::from_array(v.pos);
        if p.is_finite() {
            min_p = min_p.min(p);
            max_p = max_p.max(p);
            any = true;
        }
    }
    any.then(|| (min_p.to_array(), max_p.to_array()))
}

#[cfg(target_os = "windows")]
fn detect_dxc_path() -> Option<String> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let dxc = dir.join("dxcompiler.dll");
        let dxil = dir.join("dxil.dll");
        if dxc.is_file() && dxil.is_file() {
            return Some(dxc.to_string_lossy().into_owned());
        }
    }
    let kits_bin = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(&kits_bin) {
        let mut versions: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        for dir in versions.into_iter().rev() {
            let x64 = dir.join("x64");
            let dxc = x64.join("dxcompiler.dll");
            let dxil = x64.join("dxil.dll");
            if dxc.is_file() && dxil.is_file() {
                return Some(dxc.to_string_lossy().into_owned());
            }
        }
    }
    None
}

pub fn create_wgpu_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    #[cfg(target_os = "windows")]
    {
        // Prefer DX12 on Windows to avoid third-party Vulkan overlay loader errors and
        // mailbox swapchain flicker; explicit WGPU_BACKEND env var still overrides this.
        desc.backends = wgpu::Backends::DX12;
        // Use DirectComposition visual swapchains (`CreateSwapChainForComposition`) by default so
        // `Fullscreen::Exclusive` transitions do not fail with `DXGI_ERROR_INVALID_CALL (0x887A0001)`
        // in `CreateSwapChainForHwnd`; `WGPU_DX12_PRESENTATION_SYSTEM=Hwnd` still overrides via `.with_env()`.
        desc.backend_options.dx12.presentation_system = wgpu::Dx12SwapchainKind::DxgiFromVisual;
        // Enable DXC automatically when dxcompiler.dll + dxil.dll are available so DX12 unlocks
        // Shader Model 6.5+ and hardware DXR 1.1 inline ray queries (EXPERIMENTAL_RAY_QUERY).
        if std::env::var_os("WGPU_DX12_COMPILER").is_none()
            && let Some(dxc_path) = detect_dxc_path()
        {
            desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::DynamicDxc { dxc_path };
        }
    }
    #[cfg(target_os = "macos")]
    {
        // Prefer Apple Metal natively on macOS; explicit WGPU_BACKEND env var still overrides via .with_env().
        desc.backends = wgpu::Backends::METAL;
    }
    wgpu::Instance::new(desc.with_env())
}

fn align_up(value: u32, align: u32) -> u32 {
    value.div_ceil(align) * align
}

const RESAMPLE_BLIT_WGSL: &str = r#"
@group(0) @binding(0)
var t_src: texture_2d<f32>;
@group(0) @binding(1)
var s_linear: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = positions[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@fragment
fn fs_blit(in: VsOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(t_src, s_linear, in.uv, 0.0);
}
"#;

struct ResampleTargets {
    render_w: u32,
    render_h: u32,
    format: wgpu::TextureFormat,
    _color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,
}

struct ResampleBlitPass {
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    targets: Option<ResampleTargets>,
}

impl ResampleBlitPass {
    fn new(device: &wgpu::Device) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-resample-blit-bgl"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-resample-blit-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-resample-blit-shader"),
            source: wgpu::ShaderSource::Wgsl(RESAMPLE_BLIT_WGSL.into()),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-resample-blit-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        Self {
            bgl,
            layout,
            shader,
            sampler,
            pipelines: HashMap::new(),
            targets: None,
        }
    }

    fn ensure_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-resample-blit-pipe"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs_blit"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(format, pipe);
    }

    fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        render_w: u32,
        render_h: u32,
        format: wgpu::TextureFormat,
    ) -> (wgpu::TextureView, wgpu::TextureView) {
        let rw = render_w.max(1);
        let rh = render_h.max(1);
        let matches = self
            .targets
            .as_ref()
            .is_some_and(|t| t.render_w == rw && t.render_h == rh && t.format == format);
        if !matches {
            let color_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-resample-color"),
                size: wgpu::Extent3d {
                    width: rw,
                    height: rh,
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
            });
            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-resample-depth"),
                size: wgpu::Extent3d {
                    width: rw,
                    height: rh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-resample-blit-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.targets = Some(ResampleTargets {
                render_w: rw,
                render_h: rh,
                format,
                _color_tex: color_tex,
                color_view,
                _depth_tex: depth_tex,
                depth_view,
                blit_bg,
            });
        }
        let t = self.targets.as_ref().expect("resample targets initialized");
        (t.color_view.clone(), t.depth_view.clone())
    }

    fn encode_blit(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) {
        self.ensure_pipeline(device, format);
        let Some(ref targets) = self.targets else {
            return;
        };
        let pipe = &self.pipelines[&format];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-resample-blit-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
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
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &targets.blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

pub struct WgpuRenderer {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_name: String,
    backend_name: String,
    dxr_supported: bool,
    indirect_first_instance: bool,
    supports_bc: bool,
    supports_astc: bool,
    nvidia_probe: NvidiaProbeReport,
    project_root: Option<PathBuf>,
    project_generation: u64,
    residency_tracker: AssetResidencyTracker,
    frame_bgl: wgpu::BindGroupLayout,
    draws_bgl: wgpu::BindGroupLayout,
    tex_bgl: wgpu::BindGroupLayout,
    pbr_shader: wgpu::ShaderModule,
    pbr_layout: wgpu::PipelineLayout,
    glass_shader: wgpu::ShaderModule,
    glass_bgl: wgpu::BindGroupLayout,
    glass_layout: wgpu::PipelineLayout,
    glass_scene_copy: Option<(u32, u32, u64, wgpu::Texture, wgpu::TextureView)>,
    glass_scene_gen: u64,
    last_scene_generation: u64,
    glass_bg_cache: Option<((u64, u64), wgpu::BindGroup)>,
    id_depth_pipeline: wgpu::RenderPipeline,
    color_pipelines: HashMap<wgpu::TextureFormat, ColorPipelines>,
    custom_pipelines: HashMap<(String, wgpu::TextureFormat), Option<wgpu::RenderPipeline>>,
    custom_blend_pipelines: HashMap<(String, wgpu::TextureFormat), Option<wgpu::RenderPipeline>>,
    frame_buf: wgpu::Buffer,
    frame_bg: wgpu::BindGroup,
    draws_buf: wgpu::Buffer,
    draws_capacity: usize,
    draws_bg: wgpu::BindGroup,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    meshes: BTreeMap<String, GpuMesh>,
    static_multi_meshes: BTreeMap<String, Vec<String>>,
    skinned_assets: BTreeMap<String, zulvox_anim::SkinnedAsset>,
    skinned_meshes: BTreeMap<String, GpuSkinnedMesh>,
    vfx_mesh: Option<GpuDynamicMesh>,
    textures: BTreeMap<String, GpuTexture>,
    stream_queue: AssetStreamQueue,
    pending_stream_keys: HashMap<(String, u64, u64, u64), TypedAssetKey>,
    async_streaming: bool,
    material_bgs: HashMap<MaterialKey, wgpu::BindGroup>,
    shadow_resources: ShadowResources,
    ibl: IblResources,
    skybox: SkyboxPass,
    group3_cache: Option<((u64, u64, u64), wgpu::BindGroup)>,
    prev_view_proj: Option<Mat4>,
    postfx: PostFxPass,
    dlss_postfx: PostFxPass,
    deferred: DeferredPass,
    rtgi: RtGiPass,
    clouds: VolumetricCloudsPass,
    ocean: OceanPass,
    dxr: DxrPass,
    light2d: Light2dPass,
    gpu_cull: GpuCullPass,
    decal: DecalPass,
    fog_volume: FogVolumePass,
    gpu_particles: GpuParticlesPass,
    terrain_splat: TerrainSplatPass,
    outline_pass: OutlinePass,
    grade_2d: PostFx2dGradePass,
    default_lut: (wgpu::Texture, wgpu::TextureView),
    lut_cache: HashMap<String, (wgpu::Texture, wgpu::TextureView, u32)>,
    last_postfx_grade: ResolvedPostFxGrade,
    last_lut_key: Option<String>,
    pub selected_entity_id: Option<String>,
    material_docs: HashMap<String, MaterialDocument>,
    material_deps: HashMap<String, BTreeSet<String>>,
    known_asset_aliases: HashMap<String, BTreeSet<String>>,
    foliage_cache: HashMap<String, (u64, Vec<FoliageInstance>)>,
    probes: ReflectionProbeManager,
    upscaler: TemporalUpscaler,
    resample_blit: ResampleBlitPass,
    streamline: StreamlineBridge,
    splitscreen_blit: SplitScreenBlitPass,
    ui_pass: UiPass,
    pub last_virtual_geo_stats: VirtualGeoStats,
    pub last_batch_stats: RenderBatchStats,
    pub hovered_ui: Option<String>,
    pub pressed_ui: Option<String>,
    pub graphics_override: Option<GraphicsSettings>,
    pub splitscreen_override: Option<SplitScreenConfig>,
    pub overlay_doc: Option<UiDocument>,
    pub overlay_is_modal: bool,
    pub overlay_hovered: Option<String>,
    pub overlay_pressed: Option<String>,
    pub ui_scale: f32,
    pub ignore_manifest_render_res: bool,
    last_output_dims: (u32, u32),
    last_scene_dxr_mode: Option<RayTracingMode>,
    frame_counter: u64,
    external_frame_id: Option<u64>,
    last_sl_cam: Option<SlCameraFrameParams>,
    last_sl_depth_state: u32,
    mvec_for_fg: bool,
}

impl WgpuRenderer {
    pub fn new_offscreen(project_root: Option<PathBuf>) -> Result<Self, RenderError> {
        let req = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        };
        let instance = create_wgpu_instance();
        let adapter = pollster::block_on(instance.request_adapter(&req))
            .or_else(|_| pollster::block_on(wgpu::Instance::default().request_adapter(&req)))
            .map_err(|_| RenderError::NoAdapter)?;
        Self::from_adapter(adapter, project_root)
    }

    pub fn from_adapter(
        adapter: wgpu::Adapter,
        project_root: Option<PathBuf>,
    ) -> Result<Self, RenderError> {
        let info = adapter.get_info();
        let nvidia_probe = probe_nvidia(&info);
        let adapter_name = info.name;
        let backend_name = format!("{:?}", info.backend);
        let adapter_has_rq = adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        let adapter_has_ifi = adapter
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
        let adapter_has_bc = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let adapter_has_astc = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC);
        let (device, queue, dxr_supported, indirect_first_instance) = if adapter_has_rq {
            let mut required_limits =
                wgpu::Limits::default().using_minimum_supported_acceleration_structure_values();
            required_limits.max_storage_textures_per_shader_stage =
                required_limits.max_storage_textures_per_shader_stage.max(
                    adapter
                        .limits()
                        .max_storage_textures_per_shader_stage
                        .min(8),
                );
            let mut req_features = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
            if adapter_has_ifi {
                req_features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
            }
            if adapter_has_bc {
                req_features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
            }
            if adapter_has_astc {
                req_features |= wgpu::Features::TEXTURE_COMPRESSION_ASTC;
            }
            let desc = wgpu::DeviceDescriptor {
                label: Some("zulvox-dxr-device"),
                required_features: req_features,
                required_limits,
                // SAFETY: `EXPERIMENTAL_RAY_QUERY` is only requested when reported by the adapter
                // and falls back to a standard device on any failure.
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                ..wgpu::DeviceDescriptor::default()
            };
            match pollster::block_on(adapter.request_device(&desc)) {
                Ok((d, q)) => {
                    let ok = d
                        .features()
                        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
                    let ifi = d
                        .features()
                        .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
                    (d, q, ok, ifi)
                }
                Err(err) => {
                    tracing::warn!(
                        %err,
                        "EXPERIMENTAL_RAY_QUERY device request failed; falling back to standard device"
                    );
                    let mut fb_features = wgpu::Features::empty();
                    if adapter_has_ifi {
                        fb_features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
                    }
                    if adapter_has_bc {
                        fb_features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
                    }
                    if adapter_has_astc {
                        fb_features |= wgpu::Features::TEXTURE_COMPRESSION_ASTC;
                    }
                    let (d, q) =
                        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                            required_features: fb_features,
                            ..wgpu::DeviceDescriptor::default()
                        }))
                        .map_err(|e| RenderError::Device(e.to_string()))?;
                    let ifi = d
                        .features()
                        .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
                    (d, q, false, ifi)
                }
            }
        } else {
            let mut req_features = wgpu::Features::empty();
            if adapter_has_ifi {
                req_features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
            }
            if adapter_has_bc {
                req_features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
            }
            if adapter_has_astc {
                req_features |= wgpu::Features::TEXTURE_COMPRESSION_ASTC;
            }
            let (d, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features: req_features,
                ..wgpu::DeviceDescriptor::default()
            }))
            .map_err(|e| RenderError::Device(e.to_string()))?;
            let ifi = d
                .features()
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
            (d, q, false, ifi)
        };

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-frame-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let draws_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-draws-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pbr_tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let pbr_sampler_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-tex-bgl"),
            entries: &[
                pbr_tex_entry(0),
                pbr_sampler_entry(1),
                pbr_tex_entry(2),
                pbr_tex_entry(3),
                pbr_tex_entry(4),
                pbr_tex_entry(5),
                pbr_sampler_entry(6),
            ],
        });

        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-pbr-shader"),
            source: wgpu::ShaderSource::Wgsl(PBR_SHADER_WGSL.into()),
        });
        let glass_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-glass-shader"),
            source: wgpu::ShaderSource::Wgsl(GLASS_PBR_SHADER_WGSL.into()),
        });
        let glass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-glass-bgl"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let id_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-id-depth-shader"),
            source: wgpu::ShaderSource::Wgsl(ID_DEPTH_SHADER_WGSL.into()),
        });

        let shadow_resources = ShadowResources::new(
            &device,
            &draws_bgl,
            vertex_layout(),
            ShadowConfig::default().resolution,
        );
        let ibl = IblResources::new(&device, &queue);
        let skybox = SkyboxPass::new(&device);
        let postfx = PostFxPass::new(&device);
        let dlss_postfx = PostFxPass::new(&device);
        let deferred = DeferredPass::new(
            &device,
            &frame_bgl,
            &draws_bgl,
            &tex_bgl,
            &shadow_resources.shadow_bgl,
            vertex_layout(),
        );
        let rtgi = RtGiPass::new(&device, &queue);
        let clouds = VolumetricCloudsPass::new(&device);
        let ocean = OceanPass::new(&device, &shadow_resources.shadow_bgl);
        let dxr = if dxr_supported {
            DxrPass::new(&device, &queue)
        } else {
            DxrPass::stub()
        };
        let gpu_cull = GpuCullPass::new(&device, &draws_bgl);
        let decal = DecalPass::new(&device);
        let fog_volume = FogVolumePass::new(&device);
        let gpu_particles = GpuParticlesPass::new(&device);
        let terrain_splat = TerrainSplatPass::new(&device);
        let outline_pass = OutlinePass::new(&device);
        let grade_2d = PostFx2dGradePass::new(&device);
        let default_lut =
            upload_lut_texture(&device, &queue, "zulvox-default-lut3d", &identity_lut_3d(2));
        let probes = ReflectionProbeManager::new(&device);
        let upscaler = TemporalUpscaler::new(&device);
        let streamline =
            StreamlineBridge::try_init_with_adapter(Some(&adapter), &device, &nvidia_probe);

        let pbr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-pbr-layout"),
            bind_group_layouts: &[
                Some(&frame_bgl),
                Some(&draws_bgl),
                Some(&tex_bgl),
                Some(&shadow_resources.shadow_bgl),
            ],
            immediate_size: 0,
        });
        let glass_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-glass-layout"),
            bind_group_layouts: &[
                Some(&frame_bgl),
                Some(&draws_bgl),
                Some(&tex_bgl),
                Some(&glass_bgl),
            ],
            immediate_size: 0,
        });
        let id_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-id-layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&draws_bgl)],
            immediate_size: 0,
        });

        let id_depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-id-depth-pipeline"),
            layout: Some(&id_layout),
            vertex: wgpu::VertexState {
                module: &id_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &id_shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: ID_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: LINEAR_DEPTH_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let init_frame = FrameUniforms::zeroed();
        let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-frame-ubo"),
            contents: bytemuck::bytes_of(&init_frame),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-frame-bg"),
            layout: &frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });

        let draws_capacity = 256usize;
        let draws_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-draws-ssbo"),
            size: (draws_capacity * std::mem::size_of::<DrawUniform>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draws_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-draws-bg"),
            layout: &draws_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: draws_buf.as_entire_binding(),
            }],
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-linear-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            ..wgpu::SamplerDescriptor::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-nearest-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..wgpu::SamplerDescriptor::default()
        });

        let splitscreen_blit = SplitScreenBlitPass::new(&device);
        let resample_blit = ResampleBlitPass::new(&device);
        let light2d = Light2dPass::new(&device);
        let mut ui_pass = UiPass::new(&device, &queue);
        ui_pass.set_project_root_with_generation(project_root.clone(), 0);
        let supports_bc = device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let supports_astc = device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC);
        let mut this = Self {
            device,
            queue,
            adapter_name,
            backend_name,
            dxr_supported,
            indirect_first_instance,
            supports_bc,
            supports_astc,
            nvidia_probe,
            project_root,
            project_generation: 0,
            residency_tracker: AssetResidencyTracker::new(),
            frame_bgl,
            draws_bgl,
            tex_bgl,
            pbr_shader,
            pbr_layout,
            glass_shader,
            glass_bgl,
            glass_layout,
            glass_scene_copy: None,
            glass_scene_gen: 0,
            last_scene_generation: 0,
            glass_bg_cache: None,
            id_depth_pipeline,
            color_pipelines: HashMap::new(),
            custom_pipelines: HashMap::new(),
            custom_blend_pipelines: HashMap::new(),
            frame_buf,
            frame_bg,
            draws_buf,
            draws_capacity,
            draws_bg,
            linear_sampler,
            nearest_sampler,
            meshes: BTreeMap::new(),
            static_multi_meshes: BTreeMap::new(),
            skinned_assets: BTreeMap::new(),
            skinned_meshes: BTreeMap::new(),
            vfx_mesh: None,
            textures: BTreeMap::new(),
            stream_queue: AssetStreamQueue::default(),
            pending_stream_keys: HashMap::new(),
            async_streaming: false,
            material_bgs: HashMap::new(),
            shadow_resources,
            ibl,
            skybox,
            group3_cache: None,
            prev_view_proj: None,
            postfx,
            dlss_postfx,
            deferred,
            rtgi,
            clouds,
            ocean,
            dxr,
            light2d,
            gpu_cull,
            decal,
            fog_volume,
            gpu_particles,
            terrain_splat,
            outline_pass,
            grade_2d,
            default_lut,
            lut_cache: HashMap::new(),
            last_postfx_grade: ResolvedPostFxGrade::default(),
            last_lut_key: None,
            selected_entity_id: None,
            material_docs: HashMap::new(),
            material_deps: HashMap::new(),
            known_asset_aliases: HashMap::new(),
            foliage_cache: HashMap::new(),
            probes,
            upscaler,
            resample_blit,
            streamline,
            splitscreen_blit,
            ui_pass,
            last_virtual_geo_stats: VirtualGeoStats::default(),
            last_batch_stats: RenderBatchStats::default(),
            hovered_ui: None,
            pressed_ui: None,
            graphics_override: None,
            splitscreen_override: None,
            overlay_doc: None,
            overlay_is_modal: false,
            overlay_hovered: None,
            overlay_pressed: None,
            ui_scale: 1.0,
            ignore_manifest_render_res: false,
            last_output_dims: (1280, 720),
            last_scene_dxr_mode: None,
            frame_counter: 0,
            external_frame_id: None,
            last_sl_cam: None,
            last_sl_depth_state: D3D12_STATE_NON_PIXEL_SRV,
            mvec_for_fg: false,
        };

        // Upload 1x1 fallback PBR textures and all built-in primitives.
        this.upload_texture_rgba("__white", 1, 1, &[255, 255, 255, 255], true);
        this.upload_texture_rgba("__flat_normal", 1, 1, &[128, 128, 255, 255], false);
        this.upload_texture_rgba("__white_linear", 1, 1, &[255, 255, 255, 255], false);
        this.upload_texture_rgba("__black", 1, 1, &[0, 0, 0, 255], true);
        this.upload_texture_rgba("__streaming_placeholder", 1, 1, &[160, 168, 184, 255], true);
        for name in BUILTIN_ASSETS {
            let cpu = build_builtin_mesh(name);
            let gpu = this.upload_cpu_mesh(name, &cpu, None);
            this.meshes.insert((*name).to_string(), gpu);
        }
        this.ensure_color_pipelines(OFFSCREEN_COLOR_FORMAT);
        this.ensure_color_pipelines(HDR_COLOR_FORMAT);
        Ok(this)
    }

    pub fn adapter_info(&self) -> (String, String) {
        (self.adapter_name.clone(), self.backend_name.clone())
    }

    pub fn dxr_supported(&self) -> bool {
        self.dxr_supported
    }

    pub fn nvidia_probe(&self) -> &NvidiaProbeReport {
        &self.nvidia_probe
    }

    pub fn sync_scene_dxr_hint(&mut self, scene: &zulvox_contract::SceneDocument) {
        self.last_scene_dxr_mode = scene
            .meta
            .environment
            .as_ref()
            .and_then(|e| e.dxr.as_ref())
            .filter(|d| d.enabled)
            .map(|d| d.mode);
    }

    pub fn set_splitscreen_override(&mut self, cfg: Option<SplitScreenConfig>) {
        self.splitscreen_override = cfg;
    }

    fn effective_splitscreen(
        &self,
        world: &World,
        req_override: Option<&SplitScreenConfig>,
    ) -> Option<SplitScreenConfig> {
        let cfg = req_override
            .or(self.splitscreen_override.as_ref())
            .or_else(|| {
                world
                    .scene
                    .meta
                    .multiplayer
                    .as_ref()
                    .and_then(|m| m.split_screen.as_ref())
            })?;
        (cfg.enabled && cfg.players >= 2).then(|| cfg.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn render_splitscreen_tiles(
        &mut self,
        world: &World,
        dst_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        alpha: f32,
        cfg: &SplitScreenConfig,
    ) -> Vec<ViewportRect> {
        let viewports = compute_split_viewports(width, height, cfg);
        let clear_rgba = parse_hex_color_linear(&cfg.divider_color);
        let mut clear_enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("zulvox-split-clear-encoder"),
            });
        self.splitscreen_blit.clear_target(
            &mut clear_enc,
            dst_view,
            [clear_rgba[0], clear_rgba[1], clear_rgba[2]],
        );
        self.queue.submit(std::iter::once(clear_enc.finish()));

        // Temporarily disable temporal upscaler/SVGF reuse across split-screen tiles so
        // independent player cameras never cross-contaminate motion or history buffers.
        let saved_gfx = self.graphics_override.clone();
        if let Some(ref mut g) = self.graphics_override {
            g.upscaler = UpscalerMode::Off;
            g.render_scale = 1.0;
        }
        let saved_prev_vp = self.prev_view_proj.take();

        for vp in &viewports {
            let (tile_color_view, tile_depth_view) = {
                let tile = self.splitscreen_blit.get_or_create_tile(
                    &self.device,
                    vp.player_index,
                    vp.width,
                    vp.height,
                    format,
                );
                (tile.color_view.clone(), tile.depth_view.clone())
            };

            let cam = resolve_camera_for_player(world, vp.width, vp.height, alpha, vp.player_index);
            let unjittered_vp = cam.view_proj;
            let setup = self.build_frame_setup(
                world,
                &cam,
                unjittered_vp,
                vp.width,
                vp.height,
                false,
                false,
                [0.0, 0.0],
            );
            self.queue
                .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&setup.uniforms));
            let color_format = if setup.postfx_active {
                HDR_COLOR_FORMAT
            } else {
                format
            };
            self.ensure_color_pipelines(color_format);
            let (items, _) = self.prepare_draws(
                world,
                alpha,
                &cam,
                vp.height,
                crate::graphics_ui::compute_effective_ui_scale(
                    vp.height,
                    self.ui_scale as f64,
                    &world.ui_config,
                    world.ui_scale_override,
                ),
            );
            self.ensure_custom_pipelines(&items, color_format);
            if !items.is_empty() {
                self.ensure_draws_capacity(items.len());
                let uniforms: Vec<DrawUniform> = items.iter().map(|i| i.uniform).collect();
                self.queue
                    .write_buffer(&self.draws_buf, 0, bytemuck::cast_slice(&uniforms));
            }
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("zulvox-split-tile-encoder"),
                });
            self.encode_shadow_for_items(&mut encoder, &setup, &items);
            self.prepare_ibl_and_group3(world, &setup, color_format);
            self.encode_frame_color_passes(
                &mut encoder,
                world,
                &setup,
                &items,
                &tile_color_view,
                &tile_depth_view,
                format,
                vp.width,
                vp.height,
                setup.view_proj,
                false,
                false,
                false,
            );
            self.splitscreen_blit
                .blit_tile(&self.device, &mut encoder, dst_view, format, *vp);
            self.queue.submit(std::iter::once(encoder.finish()));
        }

        self.graphics_override = saved_gfx;
        self.prev_view_proj = saved_prev_vp;
        self.streamline.set_dlss_sr_active(false);
        self.streamline.set_dlss_rr_active(false);
        viewports
    }

    pub fn streamline_bridge(&self) -> &StreamlineBridge {
        &self.streamline
    }

    pub fn streamline_status(&self) -> &StreamlineBridgeStatus {
        self.streamline.status()
    }

    pub fn set_external_frame_id(&mut self, frame_id: Option<u64>) {
        self.external_frame_id = frame_id;
    }

    pub fn set_ui_focus_state(
        &mut self,
        focused_id: Option<String>,
        open_dropdown_id: Option<String>,
        active_text_input_id: Option<String>,
        render_dt_s: f32,
    ) {
        self.ui_pass.focused_id = focused_id;
        self.ui_pass.open_dropdown_id = open_dropdown_id;
        self.ui_pass.active_text_input_id = active_text_input_id;
        self.ui_pass.render_dt_s = render_dt_s;
    }

    pub fn set_frame_gen_mvec_enabled(&mut self, enabled: bool) {
        self.mvec_for_fg = enabled;
    }

    pub fn set_dlss_fg_proxy_state(&mut self, active: bool, fg_status: u32) {
        self.streamline.set_dlss_fg_proxy_state(active, fg_status);
    }

    pub fn last_frame_sl_guides(
        &self,
    ) -> Option<(
        &wgpu::Texture,
        &wgpu::Texture,
        u32,
        u32,
        u32,
        SlCameraFrameParams,
    )> {
        let cam = self.last_sl_cam?;
        let depth = &self.postfx.targets().hdr_depth;
        let mvec = self.upscaler.dlss_mvec_tex()?;
        Some((
            depth,
            mvec,
            cam.render_w,
            cam.render_h,
            self.last_sl_depth_state,
            cam,
        ))
    }

    pub fn ensure_reflex_for_fg(&self, min_mode: u32) {
        if self.streamline.status().reflex_supported && min_mode >= 1 {
            let _ = self.streamline.configure_reflex(&SlReflexOptions {
                mode: min_mode,
                ..SlReflexOptions::default()
            });
        }
    }

    pub fn query_dlss_optimal_settings(
        &self,
        quality: UpscalerQuality,
        out_w: u32,
        out_h: u32,
    ) -> Option<(u32, u32)> {
        let mode = match quality {
            UpscalerQuality::Performance => 1,
            UpscalerQuality::Balanced => 2,
            UpscalerQuality::Quality => 3,
            UpscalerQuality::UltraQuality => 5,
            UpscalerQuality::Native => 6,
        };
        self.streamline
            .query_dlss_optimal_settings(mode, out_w, out_h)
    }

    pub fn reflex_sleep(&self, frame_id: u64) -> bool {
        self.streamline.reflex_sleep(frame_id)
    }

    pub fn set_reflex_marker(&self, marker: u32, frame_id: u64) -> bool {
        self.streamline.set_reflex_marker(marker, frame_id)
    }

    pub fn notify_streamline_present_begin(&self, surface: Option<&wgpu::Surface<'_>>) -> bool {
        self.streamline.notify_common_present_begin(surface)
    }

    pub fn notify_streamline_present_end(&self) -> bool {
        self.streamline.notify_common_present_end()
    }

    pub fn notify_streamline_resize_pre(
        &self,
        surface: Option<&wgpu::Surface<'_>>,
        width: u32,
        height: u32,
    ) -> bool {
        self.streamline
            .notify_common_resize_pre(surface, width, height)
    }

    pub fn streamline_common_present_count(&self) -> u64 {
        self.streamline.common_present_hook_count()
    }

    pub fn streamline_present_common_missing_warnings(&self) -> u64 {
        self.streamline.present_common_missing_warnings()
    }

    pub fn graphics_capabilities(&self) -> GraphicsCapabilities {
        resolve_capabilities_with_bridge(
            &self.nvidia_probe,
            self.dxr_supported,
            self.graphics_override.as_ref(),
            self.last_scene_dxr_mode,
            Some(self.streamline.status()),
        )
    }

    pub fn invalidate_custom_shaders(&mut self) {
        self.custom_pipelines.clear();
        self.custom_blend_pipelines.clear();
        self.residency_tracker
            .bump_revisions_for_kind(AssetCacheKind::Shader);
    }

    pub fn project_generation(&self) -> u64 {
        self.project_generation
    }

    pub fn ui_project_generation(&self) -> u64 {
        self.ui_pass.project_generation()
    }

    pub fn script_dependency_revision(&self) -> u64 {
        self.residency_tracker.script_revision()
    }

    pub fn invalidate_scripts(&mut self) -> u64 {
        self.residency_tracker.bump_script_revision()
    }

    pub fn asset_cache_stats(&self) -> AssetCacheStats {
        self.residency_tracker
            .stats()
            .combine(self.ui_pass.cache_stats())
    }

    /// Invalidates cached assets matching `rel_path_or_key` and all dependent resources
    /// (materials, material bind groups, mesh sub-entries, custom pipelines, LUTs, UI images,
    /// fonts, and script revision counters).
    pub fn invalidate_asset(&mut self, rel_path_or_key: &str) {
        let mut targets: BTreeSet<String> = BTreeSet::new();
        let norm = normalize_asset_source(rel_path_or_key);
        if !norm.is_empty() {
            targets.insert(norm.clone());
        }
        if let Some(aliases) = self.known_asset_aliases.get(rel_path_or_key) {
            for a in aliases {
                targets.insert(a.clone());
            }
        }
        let lower = norm.to_ascii_lowercase();
        if lower.ends_with(".ts") || lower.ends_with(".js") || lower.ends_with(".mjs") {
            self.residency_tracker.bump_script_revision();
        }

        // Find any materials that match directly or depend on `targets` / `rel_path_or_key`.
        let mut evicted_material_ids: BTreeSet<String> = BTreeSet::new();
        let mut mat_sources_to_bump: BTreeSet<String> = BTreeSet::new();
        for (mat_id, mat_doc) in &self.material_docs {
            let direct_hit = targets.iter().any(|t| cache_id_matches_source(mat_id, t));
            let dep_hit = self.material_deps.get(mat_id).is_some_and(|deps| {
                deps.contains(rel_path_or_key) || deps.iter().any(|d| targets.contains(d))
            }) || [
                mat_doc.albedo_map.as_deref(),
                mat_doc.normal_map.as_deref(),
                mat_doc.metallic_roughness_map.as_deref(),
                mat_doc.emissive_map.as_deref(),
                mat_doc.ao_map.as_deref(),
                mat_doc.shader.as_deref(),
            ]
            .into_iter()
            .flatten()
            .any(|r| r == rel_path_or_key || targets.contains(&normalize_asset_source(r)));
            if direct_hit || dep_hit {
                evicted_material_ids.insert(mat_id.clone());
                if let Some(src) = Self::extract_source_from_cache_id(mat_id) {
                    mat_sources_to_bump.insert(src);
                }
            }
        }

        for t in &targets {
            self.residency_tracker.bump_dependency_revision(t);
        }
        for m in &mat_sources_to_bump {
            if !targets.contains(m) {
                self.residency_tracker.bump_dependency_revision(m);
            }
        }

        // Evict matching static/multi/skinned meshes and their embedded textures.
        let mut evicted_mesh_ids: BTreeSet<String> = BTreeSet::new();
        self.meshes.retain(|k, _| {
            let hit = targets.iter().any(|t| cache_id_matches_source(k, t));
            if hit {
                evicted_mesh_ids.insert(k.clone());
            }
            !hit
        });
        self.static_multi_meshes.retain(|k, subkeys| {
            let hit = targets.iter().any(|t| cache_id_matches_source(k, t));
            if hit {
                evicted_mesh_ids.insert(k.clone());
                for sk in subkeys {
                    evicted_mesh_ids.insert(sk.clone());
                }
            }
            !hit
        });
        let mut evicted_skin_ids: BTreeSet<String> = BTreeSet::new();
        self.skinned_assets.retain(|k, _| {
            let hit = targets.iter().any(|t| cache_id_matches_source(k, t));
            if hit {
                evicted_skin_ids.insert(k.clone());
            }
            !hit
        });
        self.skinned_meshes
            .retain(|_, gm| !evicted_skin_ids.contains(&gm.asset_key));

        // Evict matching textures and embedded textures of evicted meshes/skins.
        let mut any_tex_or_mat = !evicted_material_ids.is_empty();
        self.textures.retain(|k, _| {
            let direct = targets.iter().any(|t| cache_id_matches_source(k, t));
            let mesh_emb = evicted_mesh_ids.iter().any(|mid| {
                k == &format!("mesh-albedo:{mid}")
                    || k == &format!("mesh-normal:{mid}")
                    || k == &format!("mesh-mr:{mid}")
                    || k == &format!("mesh-emissive:{mid}")
                    || k == &format!("mesh-ao:{mid}")
            });
            let skin_emb = evicted_skin_ids
                .iter()
                .any(|sid| k.starts_with(&format!("skin-tex:{sid}:")));
            let hit = direct || mesh_emb || skin_emb;
            if hit {
                any_tex_or_mat = true;
            }
            !hit
        });

        self.material_docs
            .retain(|k, _| !evicted_material_ids.contains(k));
        self.material_deps
            .retain(|k, _| !evicted_material_ids.contains(k));
        if any_tex_or_mat || !evicted_mesh_ids.is_empty() || !evicted_skin_ids.is_empty() {
            self.material_bgs.clear();
            self.foliage_cache.clear();
        }

        // Evict matching custom shader pipelines.
        self.custom_pipelines
            .retain(|(k, _), _| !targets.iter().any(|t| cache_id_matches_source(k, t)));
        self.custom_blend_pipelines
            .retain(|(k, _), _| !targets.iter().any(|t| cache_id_matches_source(k, t)));

        // Evict matching LUTs.
        let mut lut_evicted = false;
        self.lut_cache.retain(|k, _| {
            let hit = targets.iter().any(|t| cache_id_matches_source(k, t));
            if hit {
                lut_evicted = true;
            }
            !hit
        });
        if lut_evicted {
            self.last_lut_key = None;
        }

        self.residency_tracker.invalidate_matching(|k| {
            targets.contains(&k.resolved_source) || mat_sources_to_bump.contains(&k.resolved_source)
        });
        self.pending_stream_keys
            .retain(|_, k| !targets.contains(&k.resolved_source));

        if self.ibl.invalidate_if_matching(&targets)
            || lower.ends_with(".hdr")
            || lower.ends_with(".exr")
        {
            self.ibl.invalidate();
            self.group3_cache = None;
            self.glass_bg_cache = None;
        }

        self.ui_pass.invalidate_asset(rel_path_or_key);
        for t in &targets {
            if t != rel_path_or_key {
                self.ui_pass.invalidate_asset(t);
            }
        }
    }

    fn extract_source_from_cache_id(cache_id: &str) -> Option<String> {
        let base = cache_id.split('#').next().unwrap_or(cache_id);
        let rest = base.strip_prefix("asset:")?;
        let (_, after_kind) = rest.split_once(':')?;
        let (_, after_pgen) = after_kind.split_once(':')?;
        let (before_rev, _) = after_pgen.rsplit_once(":r")?;
        let (source, _) = before_rev.rsplit_once(":o")?;
        Some(source.to_string())
    }

    pub fn reset_temporal_caches(&mut self) {
        self.dxr.reset_path_tracing();
        self.upscaler.reset_history();
    }

    /// Switches the active project root in place without recreating the `wgpu::Device`,
    /// keeping the swapchain surface, Streamline bridge, built-in primitives, and fallback
    /// textures alive while dropping project-scoped caches.
    pub fn set_project_root(&mut self, project_root: Option<PathBuf>) {
        self.project_generation = self.project_generation.wrapping_add(1);
        self.project_root = project_root.clone();
        self.stream_queue.invalidate_in_flight();
        self.pending_stream_keys.clear();
        self.ui_pass
            .set_project_root_with_generation(project_root, self.project_generation);
        self.lut_cache.clear();
        self.last_lut_key = None;
        self.custom_pipelines.clear();
        self.custom_blend_pipelines.clear();
        self.meshes
            .retain(|k, _| BUILTIN_ASSETS.contains(&k.as_str()));
        self.static_multi_meshes.clear();
        self.skinned_assets.clear();
        self.skinned_meshes.clear();
        self.vfx_mesh = None;
        self.textures.retain(|k, _| {
            matches!(
                k.as_str(),
                "__white"
                    | "__flat_normal"
                    | "__white_linear"
                    | "__black"
                    | "__streaming_placeholder"
            )
        });
        self.material_bgs.clear();
        self.material_docs.clear();
        self.material_deps.clear();
        self.known_asset_aliases.clear();
        self.foliage_cache.clear();
        self.group3_cache = None;
        self.glass_bg_cache = None;
        self.prev_view_proj = None;
        self.last_scene_dxr_mode = None;
        self.residency_tracker.clear_all_entries();
        self.dxr.reset_scene_caches();
        self.ibl.invalidate();
        self.upscaler.reset_history();
    }

    pub fn set_graphics_settings(
        &mut self,
        settings: Option<GraphicsSettings>,
    ) -> GraphicsCapabilities {
        if let Some(ref gfx) = settings {
            if self.streamline.status().reflex_supported {
                let mut mode = match gfx.low_latency {
                    LowLatencyMode::Off => 0,
                    LowLatencyMode::On => 1,
                    LowLatencyMode::Boost => 2,
                };
                if gfx.frame_gen && mode == 0 {
                    mode = 1; // DLSS-G mandates Reflex >= eLowLatency
                }
                let _ = self.streamline.configure_reflex(&SlReflexOptions {
                    mode,
                    ..SlReflexOptions::default()
                });
            }
            let (out_w, out_h) = self.last_output_dims;
            if self.streamline.status().dlss_sr_supported && gfx.upscaler == UpscalerMode::Dlss {
                let mode = Self::dlss_mode_for_quality(gfx.upscaler_quality);
                let _ = self.streamline.configure_dlss(&SlDlssOptions {
                    mode,
                    output_width: out_w.max(1),
                    output_height: out_h.max(1),
                    ..SlDlssOptions::default()
                });
            }
            if self.streamline.status().dlss_rr_supported
                && gfx.upscaler == UpscalerMode::Dlss
                && gfx.ray_tracing == RayTracingMode::PathTracing
            {
                let mode = Self::dlss_mode_for_quality(gfx.upscaler_quality);
                let _ = self.streamline.configure_dlss_rr(&SlDlssdOptions {
                    mode,
                    output_width: out_w.max(1),
                    output_height: out_h.max(1),
                    normal_roughness_mode: 1,
                    ..SlDlssdOptions::default()
                });
            }
        }
        self.graphics_override = settings;
        self.streamline.set_dlss_sr_active(false);
        self.streamline.set_dlss_rr_active(false);
        self.dxr.reset_path_tracing();
        self.upscaler.reset_history();
        self.graphics_capabilities()
    }

    fn dlss_mode_for_quality(quality: UpscalerQuality) -> u32 {
        match quality {
            UpscalerQuality::Performance => 1,
            UpscalerQuality::Balanced => 2,
            UpscalerQuality::Quality => 3,
            UpscalerQuality::UltraQuality => 5,
            UpscalerQuality::Native => 6,
        }
    }

    pub fn resolve_render_dims(
        &self,
        world: Option<&World>,
        req_render_res: Option<(u32, u32)>,
        out_w: u32,
        out_h: u32,
    ) -> (u32, u32, bool, bool) {
        let out_w = out_w.max(1);
        let out_h = out_h.max(1);
        let max_dim = self.device.limits().max_texture_dimension_2d.min(7680);
        let max_h = max_dim.min(4320);

        let gfx = self.graphics_override.as_ref();
        let use_temporal = gfx.is_some_and(|g| {
            g.upscaler != UpscalerMode::Off || g.anti_aliasing == AntiAliasingMode::Taa
        });

        let explicit = req_render_res
            .or_else(|| gfx.and_then(|g| g.render_width.zip(g.render_height)))
            .or_else(|| {
                if self.ignore_manifest_render_res {
                    None
                } else {
                    world.and_then(|w| w.manifest_render_width.zip(w.manifest_render_height))
                }
            });

        if let Some((ew, eh)) = explicit {
            let rw = ew.clamp(64, max_dim);
            let rh = eh.clamp(64, max_h);
            return (rw, rh, use_temporal, use_temporal);
        }

        let Some(gfx) = gfx else {
            return (out_w, out_h, false, false);
        };
        if gfx.upscaler == UpscalerMode::Dlss {
            let mode = Self::dlss_mode_for_quality(gfx.upscaler_quality);
            let opt = if gfx.ray_tracing == RayTracingMode::PathTracing
                && self.streamline.status().dlss_rr_supported
            {
                self.streamline
                    .query_dlssd_optimal_settings(mode, out_w, out_h)
            } else if self.streamline.status().dlss_sr_supported {
                self.streamline
                    .query_dlss_optimal_settings(mode, out_w, out_h)
            } else {
                None
            };
            if let Some((ow, oh)) = opt {
                let rw = ow.clamp(16, out_w.max(16));
                let rh = oh.clamp(16, out_h.max(16));
                return (rw, rh, true, true);
            }
        }
        let scale = gfx.effective_render_scale().clamp(0.5, 1.0);
        let rw = ((out_w as f32) * scale).round().max(16.0) as u32;
        let rh = ((out_h as f32) * scale).round().max(16.0) as u32;
        let rw = rw.min(out_w.max(16));
        let rh = rh.min(out_h.max(16));
        (rw, rh, use_temporal, use_temporal)
    }

    fn build_sl_cam_params(
        &self,
        setup: &FrameSetup,
        prev_vp: Mat4,
        reset: bool,
    ) -> SlCameraFrameParams {
        SlCameraFrameParams {
            view: setup.camera_view,
            proj: setup.camera_proj,
            view_proj: setup.view_proj,
            prev_view_proj: prev_vp,
            camera_pos: setup.camera_pos,
            camera_up: setup.camera_up,
            camera_right: setup.camera_right,
            camera_fwd: setup.camera_fwd.to_array(),
            near: setup.camera_near,
            far: setup.camera_far,
            fov_rad: setup.fov_rad,
            aspect: (setup.render_w.max(1) as f32) / (setup.render_h.max(1) as f32),
            jitter_ndc: setup.jitter_ndc,
            render_w: setup.render_w,
            render_h: setup.render_h,
            reset,
            orthographic: setup.camera_ortho,
        }
    }

    fn apply_jitter_to_cam(
        &self,
        cam: &mut ResolvedCamera,
        w: u32,
        h: u32,
        apply: bool,
    ) -> [f32; 2] {
        if !apply {
            return [0.0, 0.0];
        }
        let j = halton_jitter_ndc(self.frame_counter, w, h);
        let mut jitter_mat = Mat4::IDENTITY;
        jitter_mat.col_mut(3).x = j[0];
        jitter_mat.col_mut(3).y = j[1];
        cam.proj = jitter_mat * cam.proj;
        cam.view_proj = cam.proj * cam.view;
        j
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    fn ensure_color_pipelines(&mut self, format: wgpu::TextureFormat) {
        self.light2d.ensure_pipelines(
            &self.device,
            format,
            &self.frame_bgl,
            &self.draws_bgl,
            &self.tex_bgl,
        );
        if self.color_pipelines.contains_key(&format) {
            return;
        }
        let is_hdr_mrt = format == HDR_COLOR_FORMAT;
        let entry_point = if is_hdr_mrt { "fs_main_hdr" } else { "fs_main" };
        let make =
            |label: &str, alpha_blend: bool, depth_write: bool, cull_mode: Option<wgpu::Face>| {
                let targets_single = [Some(wgpu::ColorTargetState {
                    format,
                    blend: alpha_blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })];
                let targets_mrt = [
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: alpha_blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: HDR_COLOR_FORMAT,
                        blend: None,
                        // Alpha-blended sprites, glass & VFX must never overwrite opaque normal/roughness.
                        write_mask: if alpha_blend {
                            wgpu::ColorWrites::empty()
                        } else {
                            wgpu::ColorWrites::ALL
                        },
                    }),
                ];
                let targets: &[Option<wgpu::ColorTargetState>] = if is_hdr_mrt {
                    &targets_mrt
                } else {
                    &targets_single
                };
                self.device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some(label),
                        layout: Some(&self.pbr_layout),
                        vertex: wgpu::VertexState {
                            module: &self.pbr_shader,
                            entry_point: Some("vs_main"),
                            buffers: &[Some(vertex_layout())],
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                        },
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::TriangleList,
                            cull_mode,
                            ..wgpu::PrimitiveState::default()
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format: DEPTH_FORMAT,
                            depth_write_enabled: Some(depth_write),
                            depth_compare: Some(wgpu::CompareFunction::LessEqual),
                            stencil: wgpu::StencilState::default(),
                            bias: wgpu::DepthBiasState::default(),
                        }),
                        multisample: wgpu::MultisampleState::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &self.pbr_shader,
                            entry_point: Some(entry_point),
                            targets,
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                        }),
                        multiview_mask: None,
                        cache: None,
                    })
            };
        let make_glass = |label: &str, cull_mode: Option<wgpu::Face>| {
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&self.glass_layout),
                    vertex: wgpu::VertexState {
                        module: &self.glass_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[Some(vertex_layout())],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode,
                        ..wgpu::PrimitiveState::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &self.glass_shader,
                        entry_point: Some("fs_glass"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                })
        };
        let opaque = make("zulvox-pbr-opaque", false, true, Some(wgpu::Face::Back));
        let opaque_ds = make("zulvox-pbr-opaque-ds", false, true, None);
        let trans = make("zulvox-pbr-trans", true, false, Some(wgpu::Face::Back));
        let trans_ds = make("zulvox-pbr-trans-ds", true, false, None);
        let sprite = make("zulvox-sprite-alpha", true, false, None);
        let (glass, glass_ds) = if is_hdr_mrt {
            (
                Some(make_glass("zulvox-pbr-glass", Some(wgpu::Face::Back))),
                Some(make_glass("zulvox-pbr-glass-ds", None)),
            )
        } else {
            (None, None)
        };
        self.color_pipelines.insert(
            format,
            ColorPipelines {
                opaque,
                opaque_ds,
                trans,
                trans_ds,
                sprite,
                glass,
                glass_ds,
            },
        );
    }

    fn is_safe_relative_path(path: &str) -> bool {
        if path.is_empty() || path.starts_with('/') || path.starts_with('\\') {
            return false;
        }
        let bytes = path.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return false;
        }
        path.split(['/', '\\']).all(|seg| seg != "..")
    }

    fn ensure_custom_pipelines(&mut self, items: &[DrawItem], format: wgpu::TextureFormat) {
        for item in items {
            let (Some(shader_cache_id), Some(shader_source)) =
                (&item.custom_shader_key, &item.custom_shader_source)
            else {
                continue;
            };
            let is_blend = item.is_translucent_3d || item.is_alpha_2d;
            let cache_key = (shader_cache_id.clone(), format);
            let already_compiled = if is_blend {
                self.custom_blend_pipelines
                    .get(&cache_key)
                    .is_some_and(Option::is_some)
            } else {
                self.custom_pipelines
                    .get(&cache_key)
                    .is_some_and(Option::is_some)
            };
            let mut opt_h = DefaultHasher::new();
            is_blend.hash(&mut opt_h);
            format.hash(&mut opt_h);
            let dep_rev = self.residency_tracker.dependency_revision(shader_source);
            let typed_key = TypedAssetKey::new(
                self.project_generation,
                AssetCacheKind::Shader,
                shader_source,
                opt_h.finish(),
                dep_rev,
            );
            if already_compiled {
                self.residency_tracker.touch(&typed_key, self.frame_counter);
                continue;
            }
            if !self
                .residency_tracker
                .can_attempt(&typed_key, self.frame_counter)
            {
                continue;
            }
            match self.compile_custom_pipeline_from_source(
                shader_cache_id,
                shader_source,
                format,
                is_blend,
            ) {
                Ok((pipe, src_bytes)) => {
                    self.residency_tracker.mark_resident(
                        typed_key,
                        src_bytes,
                        0,
                        self.frame_counter,
                    );
                    if is_blend {
                        self.custom_blend_pipelines.insert(cache_key, Some(pipe));
                    } else {
                        self.custom_pipelines.insert(cache_key, Some(pipe));
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        shader_key = %shader_cache_id,
                        path = %shader_source,
                        %err,
                        "custom shader pipeline unavailable; falling back to standard PBR"
                    );
                    self.residency_tracker
                        .mark_failed(typed_key, err, self.frame_counter);
                }
            }
        }
    }

    fn compile_custom_pipeline_from_source(
        &self,
        shader_key: &str,
        rel_path: &str,
        format: wgpu::TextureFormat,
        alpha_blend: bool,
    ) -> Result<(wgpu::RenderPipeline, u64), String> {
        if !Self::is_safe_relative_path(rel_path) {
            return Err("custom shader path is not project-relative".to_string());
        }
        let root = self
            .project_root
            .as_ref()
            .ok_or_else(|| "no project root set".to_string())?;
        let full = root.join(rel_path);
        let source = std::fs::read_to_string(&full)
            .map_err(|err| format!("failed to read custom shader file: {err}"))?;
        let src_bytes = source.len() as u64;
        let report = zulvox_critic::validate_wgsl_source(&source, Some(rel_path));
        if !report.ok {
            return Err(format!(
                "custom shader failed validation: {:?}",
                report.findings
            ));
        }
        let composed = compose_custom_pbr_wgsl(&source);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(shader_key),
                source: wgpu::ShaderSource::Wgsl(composed.into()),
            });
        let is_hdr_mrt = format == HDR_COLOR_FORMAT;
        let entry_point = if is_hdr_mrt { "fs_main_hdr" } else { "fs_main" };
        let targets_single = [Some(wgpu::ColorTargetState {
            format,
            blend: alpha_blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let targets_mrt = [
            Some(wgpu::ColorTargetState {
                format,
                blend: alpha_blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: HDR_COLOR_FORMAT,
                blend: None,
                write_mask: if alpha_blend {
                    wgpu::ColorWrites::empty()
                } else {
                    wgpu::ColorWrites::ALL
                },
            }),
        ];
        let targets: &[Option<wgpu::ColorTargetState>] = if is_hdr_mrt {
            &targets_mrt
        } else {
            &targets_single
        };
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(shader_key),
                layout: Some(&self.pbr_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(vertex_layout())],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(!alpha_blend),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry_point),
                    targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU validation rejected custom shader: {err}"));
        }
        Ok((pipeline, src_bytes))
    }

    fn ensure_draws_capacity(&mut self, needed: usize) {
        if needed <= self.draws_capacity {
            return;
        }
        let next_cap = needed.next_power_of_two().max(256);
        self.draws_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-draws-ssbo"),
            size: (next_cap * std::mem::size_of::<DrawUniform>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.draws_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-draws-bg"),
            layout: &self.draws_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: self.draws_buf.as_entire_binding(),
            }],
        });
        self.draws_capacity = next_cap;
    }

    fn upload_texture_rgba(&mut self, key: &str, width: u32, height: u32, rgba: &[u8], srgb: bool) {
        let format = if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(key),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let (mean_linear_rgb, active_luma_fraction, rgba_512) =
            compute_tex_stats_and_512(width, height, rgba, srgb);
        self.textures.insert(
            key.to_string(),
            GpuTexture {
                _tex: tex,
                view,
                width,
                height,
                mean_linear_rgb,
                active_luma_fraction,
                rgba_512,
            },
        );
    }

    /// Enables or disables non-blocking background texture streaming.
    pub fn set_async_streaming(&mut self, enabled: bool) {
        self.async_streaming = enabled;
    }

    pub fn supports_bc(&self) -> bool {
        self.supports_bc
    }

    pub fn supports_astc(&self) -> bool {
        self.supports_astc
    }

    pub fn streaming_stats(&self) -> StreamingStats {
        self.stream_queue.stats()
    }

    /// Uploads a parsed [`Ktx2Image`], using native BC7/ASTC compressed texture uploads when
    /// supported by the GPU device and falling back to CPU RGBA8 decode otherwise.
    pub fn upload_texture_ktx2(&mut self, key: &str, img: &Ktx2Image) -> Result<(), RenderError> {
        let can_native = match img.format {
            Ktx2Format::Rgba8Srgb | Ktx2Format::Rgba8Unorm => true,
            Ktx2Format::Bc7Srgb | Ktx2Format::Bc7Unorm => self.supports_bc,
            Ktx2Format::Astc4x4Srgb | Ktx2Format::Astc4x4Unorm => self.supports_astc,
        };
        if !can_native {
            let (w, h, rgba) =
                decode_ktx2_level0_to_rgba(img).map_err(RenderError::InvalidRequest)?;
            self.upload_texture_rgba(key, w, h, &rgba, img.format.is_srgb());
            return Ok(());
        }
        let is_compressed = img.format.is_bc7() || img.format.is_astc();
        let valid_levels: Vec<_> = if is_compressed {
            img.levels
                .iter()
                .filter(|l| l.width.is_multiple_of(4) && l.height.is_multiple_of(4))
                .collect()
        } else {
            img.levels.iter().collect()
        };
        if valid_levels.is_empty()
            || (is_compressed && (!img.width.is_multiple_of(4) || !img.height.is_multiple_of(4)))
        {
            let (w, h, rgba) =
                decode_ktx2_level0_to_rgba(img).map_err(RenderError::InvalidRequest)?;
            self.upload_texture_rgba(key, w, h, &rgba, img.format.is_srgb());
            return Ok(());
        }
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(key),
            size: wgpu::Extent3d {
                width: img.width,
                height: img.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: valid_levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: img.format.to_wgpu_format(),
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        for (mip, lvl) in valid_levels.iter().enumerate() {
            let (bpr, rpi) = if is_compressed {
                (lvl.width.div_ceil(4) * 16, lvl.height.div_ceil(4))
            } else {
                (lvl.width * 4, lvl.height)
            };
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: mip as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &lvl.data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(rpi),
                },
                wgpu::Extent3d {
                    width: lvl.width,
                    height: lvl.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let (mean_linear_rgb, active_luma_fraction, rgba_512) =
            if let Ok((dw, dh, rgba)) = decode_ktx2_level0_to_rgba(img) {
                compute_tex_stats_and_512(dw, dh, &rgba, img.format.is_srgb())
            } else {
                ([0.5, 0.5, 0.5], 0.0, Vec::new())
            };
        self.textures.insert(
            key.to_string(),
            GpuTexture {
                _tex: tex,
                view,
                width: img.width,
                height: img.height,
                mean_linear_rgb,
                active_luma_fraction,
                rgba_512,
            },
        );
        self.material_bgs.clear();
        Ok(())
    }

    fn apply_streamed_texture(&mut self, item: CompletedTexture) {
        let typed_key_opt = self.pending_stream_keys.remove(&(
            item.key.clone(),
            item.project_generation,
            item.scene_generation,
            item.dependency_revision,
        ));
        let is_stale_project = item.project_generation != self.project_generation;
        let is_stale_scene = item.scene_generation != self.last_scene_generation;
        let resolved_src = typed_key_opt
            .as_ref()
            .map(|tk| tk.resolved_source.clone())
            .or_else(|| Self::extract_source_from_cache_id(&item.key));
        let is_stale_rev = resolved_src.as_deref().is_some_and(|src| {
            self.residency_tracker.dependency_revision(src) != item.dependency_revision
        });
        if is_stale_project || is_stale_scene || is_stale_rev {
            self.residency_tracker.record_stale_discarded();
            if let Some(tk) = typed_key_opt {
                self.residency_tracker.remove(&tk);
            }
            return;
        }

        let key = item.key;
        match item.payload {
            Ok(DecodedTexturePayload::Rgba8 {
                width,
                height,
                rgba,
                srgb,
            }) => {
                let cpu_bytes = rgba.len() as u64;
                let gpu_bytes = u64::from(width) * u64::from(height) * 4;
                self.upload_texture_rgba(&key, width, height, &rgba, srgb);
                self.material_bgs.clear();
                if let Some(tk) = typed_key_opt {
                    self.residency_tracker.mark_resident(
                        tk,
                        cpu_bytes,
                        gpu_bytes,
                        self.frame_counter,
                    );
                }
            }
            Ok(DecodedTexturePayload::Ktx2(img)) => {
                let bytes: u64 = img.levels.iter().map(|l| l.data.len() as u64).sum();
                match self.upload_texture_ktx2(&key, &img) {
                    Ok(()) => {
                        if let Some(tk) = typed_key_opt {
                            self.residency_tracker.mark_resident(
                                tk,
                                bytes,
                                bytes,
                                self.frame_counter,
                            );
                        }
                    }
                    Err(err) => {
                        tracing::warn!(%key, %err, "KTX2 upload failed during streaming");
                        if let Some(tk) = typed_key_opt {
                            self.residency_tracker.mark_failed(
                                tk,
                                err.to_string(),
                                self.frame_counter,
                            );
                        }
                    }
                }
            }
            Err(err) => {
                tracing::warn!(%key, %err, "async texture stream failed");
                if let Some(tk) = typed_key_opt {
                    self.residency_tracker
                        .mark_failed(tk, err, self.frame_counter);
                }
            }
        }
    }

    /// Uploads up to `budget` completed background texture decodes into GPU memory.
    pub fn pump_streaming(&mut self, budget: usize) -> usize {
        let ready = self.stream_queue.poll_ready(budget);
        let n = ready.len();
        for item in ready {
            self.apply_streamed_texture(item);
        }
        n
    }

    /// Blocks until all in-flight streamed textures finish decoding and uploads them.
    pub fn drain_streaming_sync(&mut self) -> usize {
        let ready = self.stream_queue.drain_blocking();
        let n = ready.len();
        for item in ready {
            self.apply_streamed_texture(item);
        }
        n
    }

    fn texture_typed_key(&self, rel_path: &str, srgb: bool) -> TypedAssetKey {
        let resolved_source = normalize_asset_source(rel_path);
        let dep_rev = self.residency_tracker.dependency_revision(&resolved_source);
        let import_options = hash_import_options(&[u8::from(srgb)]);
        TypedAssetKey::new(
            self.project_generation,
            AssetCacheKind::Texture,
            &resolved_source,
            import_options,
            dep_rev,
        )
    }

    fn load_image_texture(&mut self, rel_path: &str, srgb: bool) -> Option<(String, u32, u32)> {
        let resolved_source = normalize_asset_source(rel_path);
        if !is_safe_cache_rel_path(&resolved_source) {
            return None;
        }
        let typed_key = self.texture_typed_key(&resolved_source, srgb);
        let key = typed_key.to_cache_id();
        if let Some(t) = self.textures.get(&key) {
            self.residency_tracker.touch(&typed_key, self.frame_counter);
            return Some((key, t.width, t.height));
        }
        if !self
            .residency_tracker
            .can_attempt(&typed_key, self.frame_counter)
        {
            if self.async_streaming
                && self.stream_queue.is_in_flight_tagged(
                    &key,
                    self.project_generation,
                    self.last_scene_generation,
                    typed_key.dependency_revision,
                )
            {
                let p = self.textures.get("__streaming_placeholder")?;
                return Some(("__streaming_placeholder".to_string(), p.width, p.height));
            }
            return None;
        }
        let root = self.project_root.as_ref()?;
        let full = root.join(&resolved_source);
        if self.async_streaming {
            let queued = self.stream_queue.request_texture_tagged(
                key.clone(),
                full,
                srgb,
                self.project_generation,
                self.last_scene_generation,
                typed_key.dependency_revision,
            );
            if queued {
                self.residency_tracker.mark_pending(
                    typed_key.clone(),
                    self.project_generation,
                    self.last_scene_generation,
                );
                self.pending_stream_keys.insert(
                    (
                        key,
                        self.project_generation,
                        self.last_scene_generation,
                        typed_key.dependency_revision,
                    ),
                    typed_key,
                );
            }
            let p = self.textures.get("__streaming_placeholder")?;
            return Some(("__streaming_placeholder".to_string(), p.width, p.height));
        }
        let bytes = match std::fs::read(&full) {
            Ok(b) => b,
            Err(e) => {
                self.residency_tracker
                    .mark_failed(typed_key, e.to_string(), self.frame_counter);
                return None;
            }
        };
        if is_ktx2_path(&full) || is_ktx2_bytes(&bytes) {
            let img = match parse_ktx2(&bytes) {
                Ok(i) => i,
                Err(e) => {
                    self.residency_tracker
                        .mark_failed(typed_key, e, self.frame_counter);
                    return None;
                }
            };
            let (w, h) = (img.width, img.height);
            let total_bytes: u64 = img.levels.iter().map(|l| l.data.len() as u64).sum();
            if let Err(e) = self.upload_texture_ktx2(&key, &img) {
                self.residency_tracker
                    .mark_failed(typed_key, e.to_string(), self.frame_counter);
                return None;
            }
            self.residency_tracker.mark_resident(
                typed_key,
                total_bytes,
                total_bytes,
                self.frame_counter,
            );
            return Some((key, w, h));
        }
        let img = match image::load_from_memory(&bytes) {
            Ok(i) => i.to_rgba8(),
            Err(e) => {
                self.residency_tracker
                    .mark_failed(typed_key, e.to_string(), self.frame_counter);
                return None;
            }
        };
        let (w, h) = img.dimensions();
        let raw = img.into_raw();
        let cpu_bytes = raw.len() as u64;
        let gpu_bytes = u64::from(w) * u64::from(h) * 4;
        self.upload_texture_rgba(&key, w, h, &raw, srgb);
        self.residency_tracker
            .mark_resident(typed_key, cpu_bytes, gpu_bytes, self.frame_counter);
        Some((key, w, h))
    }

    fn resolve_mesh_map(
        &mut self,
        world: &World,
        opt_ref: Option<&str>,
        srgb: bool,
    ) -> Option<String> {
        let raw = opt_ref?;
        let rel_path = if let Some(decl) = world.scene.assets.get(raw) {
            let norm = normalize_asset_source(&decl.path);
            self.known_asset_aliases
                .entry(raw.to_string())
                .or_default()
                .insert(norm);
            decl.path.as_str()
        } else {
            raw
        };
        if !Self::is_safe_relative_path(rel_path) {
            return None;
        }
        self.load_image_texture(rel_path, srgb).map(|(k, _, _)| k)
    }

    fn ensure_material_bg(&mut self, key: &MaterialKey) {
        if self.material_bgs.contains_key(key) {
            return;
        }
        let get_view = |name: &str, fallback: &str| -> &wgpu::TextureView {
            &self
                .textures
                .get(name)
                .unwrap_or_else(|| &self.textures[fallback])
                .view
        };
        let albedo_sampler = if key.nearest {
            &self.nearest_sampler
        } else {
            &self.linear_sampler
        };
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-material-bg"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(get_view(&key.albedo, "__white")),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(albedo_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(get_view(
                        &key.normal,
                        "__flat_normal",
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(get_view(
                        &key.mr,
                        "__white_linear",
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(get_view(
                        &key.emissive,
                        "__black",
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(get_view(
                        &key.ao,
                        "__white_linear",
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });
        self.material_bgs.insert(key.clone(), bg);
    }

    fn upload_cpu_mesh(
        &mut self,
        label: &str,
        cpu: &CpuMesh,
        tex_override: Option<String>,
    ) -> GpuMesh {
        let texture_key = if let Some(tk) = tex_override {
            Some(tk)
        } else if let Some((w, h, ref rgba)) = cpu.texture_rgba {
            let tk = format!("mesh-albedo:{label}");
            self.upload_texture_rgba(&tk, w, h, rgba, true);
            Some(tk)
        } else {
            None
        };
        let normal_key = cpu.normal_rgba.as_ref().map(|(w, h, rgba)| {
            let tk = format!("mesh-normal:{label}");
            self.upload_texture_rgba(&tk, *w, *h, rgba, false);
            tk
        });
        let mr_key = cpu.metallic_roughness_rgba.as_ref().map(|(w, h, rgba)| {
            let tk = format!("mesh-mr:{label}");
            self.upload_texture_rgba(&tk, *w, *h, rgba, false);
            tk
        });
        let emissive_key = cpu.emissive_rgba.as_ref().map(|(w, h, rgba)| {
            let tk = format!("mesh-emissive:{label}");
            self.upload_texture_rgba(&tk, *w, *h, rgba, true);
            tk
        });
        let ao_key = cpu.ao_rgba.as_ref().map(|(w, h, rgba)| {
            let tk = format!("mesh-ao:{label}");
            self.upload_texture_rgba(&tk, *w, *h, rgba, false);
            tk
        });
        let vb_usage = if self.dxr_supported {
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::BLAS_INPUT
        } else {
            wgpu::BufferUsages::VERTEX
        };
        let ib_usage = if self.dxr_supported {
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::BLAS_INPUT
        } else {
            wgpu::BufferUsages::INDEX
        };
        let vb = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&cpu.vertices),
                usage: vb_usage,
            });
        let ib = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&cpu.indices),
                usage: ib_usage,
            });
        let local_aabb = compute_local_aabb_from_verts(&cpu.vertices);
        GpuMesh {
            vb,
            ib,
            index_count: cpu.indices.len() as u32,
            cpu_positions: cpu.vertices.iter().map(|v| v.pos).collect(),
            cpu_normals: cpu.vertices.iter().map(|v| v.normal).collect(),
            cpu_uvs: cpu.vertices.iter().map(|v| v.uv).collect(),
            cpu_colors: cpu.vertices.iter().map(|v| v.color).collect(),
            cpu_indices: cpu.indices.clone(),
            local_aabb,
            virtual_mesh: None,
            base_color: cpu.base_color,
            metallic: cpu.metallic,
            roughness: cpu.roughness,
            normal_scale: cpu.normal_scale,
            emissive_factor: cpu.emissive_factor,
            emissive_strength: cpu.emissive_strength,
            alpha_mode: cpu.alpha_mode,
            alpha_cutoff: cpu.alpha_cutoff,
            double_sided: cpu.double_sided,
            transmission: cpu.transmission,
            ior: cpu.ior,
            texture_key,
            normal_key,
            mr_key,
            emissive_key,
            ao_key,
        }
    }

    fn cpu_mesh_byte_sizes(cpu: &CpuMesh) -> (u64, u64) {
        let vert_bytes = (cpu.vertices.len() * std::mem::size_of::<Vertex3D>()) as u64;
        let idx_bytes = (cpu.indices.len() * std::mem::size_of::<u32>()) as u64;
        let emb_bytes: u64 = [
            cpu.texture_rgba.as_ref().map(|(_, _, b)| b.len() as u64),
            cpu.normal_rgba.as_ref().map(|(_, _, b)| b.len() as u64),
            cpu.metallic_roughness_rgba
                .as_ref()
                .map(|(_, _, b)| b.len() as u64),
            cpu.emissive_rgba.as_ref().map(|(_, _, b)| b.len() as u64),
            cpu.ao_rgba.as_ref().map(|(_, _, b)| b.len() as u64),
        ]
        .into_iter()
        .flatten()
        .sum();
        let total = vert_bytes + idx_bytes + emb_bytes;
        (total, total)
    }

    fn ensure_mesh_asset(&mut self, world: &World, asset_key: &str) -> Option<MeshAssetRef> {
        if asset_key.starts_with("builtin:") {
            return self
                .meshes
                .contains_key(asset_key)
                .then(|| MeshAssetRef::Static(asset_key.to_string()));
        }
        let decl = world.scene.assets.get(asset_key)?;
        if !Self::is_safe_relative_path(&decl.path) {
            return None;
        }
        let resolved_source = normalize_asset_source(&decl.path);
        self.known_asset_aliases
            .entry(asset_key.to_string())
            .or_default()
            .insert(resolved_source.clone());
        let dep_rev = self.residency_tracker.dependency_revision(&resolved_source);
        let typed_key = TypedAssetKey::new(
            self.project_generation,
            AssetCacheKind::Mesh,
            &resolved_source,
            0,
            dep_rev,
        );
        let cache_id = typed_key.to_cache_id();
        let skinned_typed_key = TypedAssetKey::new(
            self.project_generation,
            AssetCacheKind::SkinnedMesh,
            &resolved_source,
            0,
            dep_rev,
        );
        let skinned_cache_id = skinned_typed_key.to_cache_id();

        if self.skinned_assets.contains_key(&skinned_cache_id) {
            self.residency_tracker
                .touch(&skinned_typed_key, self.frame_counter);
            return Some(MeshAssetRef::Skinned(skinned_cache_id));
        }
        if let Some(keys) = self.static_multi_meshes.get(&cache_id) {
            self.residency_tracker.touch(&typed_key, self.frame_counter);
            return Some(MeshAssetRef::StaticMulti(keys.clone()));
        }
        if self.meshes.contains_key(&cache_id) {
            self.residency_tracker.touch(&typed_key, self.frame_counter);
            return Some(MeshAssetRef::Static(cache_id));
        }
        if !self
            .residency_tracker
            .can_attempt(&typed_key, self.frame_counter)
        {
            return None;
        }
        let root = self.project_root.as_ref()?;
        let full = root.join(&resolved_source);
        if full.exists() && zulvox_anim::is_skinned_gltf(&full) {
            match zulvox_anim::load_skinned_gltf(&full) {
                Ok(asset) => {
                    let vert_bytes = (asset.vertices.len() * 64) as u64;
                    let idx_bytes = (asset.indices.len() * 4) as u64;
                    let tex_bytes: u64 = asset.textures.iter().map(|t| t.rgba.len() as u64).sum();
                    self.residency_tracker.mark_resident(
                        skinned_typed_key,
                        vert_bytes + idx_bytes + tex_bytes,
                        vert_bytes + idx_bytes + tex_bytes,
                        self.frame_counter,
                    );
                    self.skinned_assets.insert(skinned_cache_id.clone(), asset);
                    return Some(MeshAssetRef::Skinned(skinned_cache_id));
                }
                Err(err) => {
                    self.residency_tracker.mark_failed(
                        typed_key,
                        err.to_string(),
                        self.frame_counter,
                    );
                    return None;
                }
            }
        }
        let cpus = match load_gltf_meshes(&full) {
            Ok(c) if !c.is_empty() => c,
            Ok(_) => {
                self.residency_tracker.mark_failed(
                    typed_key,
                    "glTF contains no mesh primitives",
                    self.frame_counter,
                );
                return None;
            }
            Err(err) => {
                self.residency_tracker
                    .mark_failed(typed_key, err, self.frame_counter);
                return None;
            }
        };
        if cpus.len() == 1 {
            let (cpu_bytes, gpu_bytes) = Self::cpu_mesh_byte_sizes(&cpus[0]);
            let gpu = self.upload_cpu_mesh(&cache_id, &cpus[0], None);
            self.residency_tracker.mark_resident(
                typed_key,
                cpu_bytes,
                gpu_bytes,
                self.frame_counter,
            );
            self.meshes.insert(cache_id.clone(), gpu);
            Some(MeshAssetRef::Static(cache_id))
        } else {
            let mut total_cpu = 0u64;
            let mut total_gpu = 0u64;
            let mut keys = Vec::with_capacity(cpus.len());
            for (i, cpu) in cpus.iter().enumerate() {
                let (c, g) = Self::cpu_mesh_byte_sizes(cpu);
                total_cpu = total_cpu.saturating_add(c);
                total_gpu = total_gpu.saturating_add(g);
                let sub_key = format!("{cache_id}#sub{i}");
                let gpu = self.upload_cpu_mesh(&sub_key, cpu, None);
                self.meshes.insert(sub_key.clone(), gpu);
                keys.push(sub_key);
            }
            self.residency_tracker.mark_resident(
                typed_key,
                total_cpu,
                total_gpu,
                self.frame_counter,
            );
            self.static_multi_meshes.insert(cache_id, keys.clone());
            Some(MeshAssetRef::StaticMulti(keys))
        }
    }

    fn update_skinned_mesh(
        &mut self,
        entity_id: &str,
        asset_key: &str,
        ent: &zulvox_sim::EntityState,
        model: Mat4,
        world: &World,
    ) -> Option<(f32, f32, [f32; 3], f32)> {
        let asset = self.skinned_assets.get(asset_key)?;
        if asset.vertices.is_empty() || asset.indices.is_empty() {
            return None;
        }
        let mut pose = if let Some(Component::Animator(anim)) = ent.components.get("animator")
            && let Some(ref gkey) = anim.graph
            && let Some(graph) = world.anim_graph(gkey)
            && let Some(ref gs) = ent.anim_graph_state
        {
            zulvox_anim::evaluate_anim_graph_pose(asset, graph, gs)
        } else {
            let (clip_name, time_s, looped) = match ent.components.get("animator") {
                Some(Component::Animator(anim)) => {
                    let requested = ent.anim_clip.as_deref().unwrap_or(anim.clip.as_str());
                    let resolved = resolve_anim_clip_name(asset, requested);
                    (
                        resolved,
                        ent.anim_time,
                        ent.anim_loop_override.unwrap_or(anim.looped),
                    )
                }
                _ => {
                    let requested = ent.anim_clip.as_deref().unwrap_or("idle");
                    let resolved = resolve_anim_clip_name(asset, requested);
                    (
                        resolved,
                        ent.anim_time,
                        ent.anim_loop_override.unwrap_or(true),
                    )
                }
            };
            let curr_pose = zulvox_anim::evaluate_clip(asset, clip_name, time_s, looped);
            if let Some(ref prev_clip) = ent.anim_prev_clip
                && ent.anim_blend_duration > 1e-5
                && ent.anim_blend_elapsed < ent.anim_blend_duration
            {
                let prev_resolved = resolve_anim_clip_name(asset, prev_clip);
                let prev_pose =
                    zulvox_anim::evaluate_clip(asset, prev_resolved, ent.anim_prev_time, looped);
                let factor = (ent.anim_blend_elapsed / ent.anim_blend_duration).clamp(0.0, 1.0);
                zulvox_anim::blend_poses(&prev_pose, &curr_pose, factor)
            } else {
                curr_pose
            }
        };
        if let Some(Component::Animator(anim)) = ent.components.get("animator") {
            for chain in &anim.ik_chains {
                let ov = ent.ik_overrides.get(&chain.name);
                zulvox_anim::solve_two_bone_ik(asset, &mut pose, model, chain, ov);
            }
        }
        if let Some(ref hr) = ent.hit_reaction {
            zulvox_anim::apply_hit_reaction(asset, &mut pose, hr);
        }
        let skinned = zulvox_anim::skin_mesh_vertices(asset, &pose);
        let metallic = asset.metallic;
        let roughness = asset.roughness;
        let emissive_factor = asset.emissive_factor;
        let emissive_strength = asset.emissive_strength;

        let needs_rebuild = match self.skinned_meshes.get(entity_id) {
            Some(gm) => {
                gm.asset_key != asset_key
                    || gm.vertex_count != asset.vertices.len()
                    || gm.index_count != asset.indices.len() as u32
            }
            None => true,
        };
        if needs_rebuild {
            let mut verts = Vec::with_capacity(asset.vertices.len());
            for (src, (pos, normal)) in asset.vertices.iter().zip(skinned.iter()) {
                verts.push(Vertex3D {
                    pos: *pos,
                    normal: *normal,
                    uv: src.uv,
                    color: src.color,
                });
            }
            let vb_usage = if self.dxr_supported {
                wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::BLAS_INPUT
            } else {
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST
            };
            let ib_usage = if self.dxr_supported {
                wgpu::BufferUsages::INDEX | wgpu::BufferUsages::BLAS_INPUT
            } else {
                wgpu::BufferUsages::INDEX
            };
            let vb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(entity_id),
                    contents: bytemuck::cast_slice(&verts),
                    usage: vb_usage,
                });
            let ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(entity_id),
                    contents: bytemuck::cast_slice(&asset.indices),
                    usage: ib_usage,
                });
            self.skinned_meshes.insert(
                entity_id.to_string(),
                GpuSkinnedMesh {
                    asset_key: asset_key.to_string(),
                    vb,
                    ib,
                    vertex_count: verts.len(),
                    index_count: asset.indices.len() as u32,
                    indices: asset.indices.clone(),
                    scratch_verts: verts,
                },
            );
        } else {
            let gm = self
                .skinned_meshes
                .get_mut(entity_id)
                .expect("checked skinned mesh entry");
            gm.scratch_verts.clear();
            for (src, (pos, normal)) in asset.vertices.iter().zip(skinned.iter()) {
                gm.scratch_verts.push(Vertex3D {
                    pos: *pos,
                    normal: *normal,
                    uv: src.uv,
                    color: src.color,
                });
            }
            self.queue
                .write_buffer(&gm.vb, 0, bytemuck::cast_slice(&gm.scratch_verts));
        }
        Some((metallic, roughness, emissive_factor, emissive_strength))
    }

    fn ensure_skinned_tex(
        &mut self,
        asset_key: &str,
        tex_idx: usize,
        srgb: bool,
    ) -> Option<String> {
        let key = format!(
            "skin-tex:{asset_key}:{tex_idx}:{}",
            if srgb { "srgb" } else { "lin" }
        );
        if self.textures.contains_key(&key) {
            return Some(key);
        }
        let (w, h, rgba) = {
            let asset = self.skinned_assets.get(asset_key)?;
            let tex = asset.textures.get(tex_idx)?;
            if tex.width == 0 || tex.height == 0 || tex.rgba.is_empty() {
                return None;
            }
            (tex.width, tex.height, tex.rgba.clone())
        };
        self.upload_texture_rgba(&key, w, h, &rgba, srgb);
        Some(key)
    }

    fn ensure_glass_scene_copy(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        src_hdr: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> wgpu::BindGroup {
        let w = width.max(1);
        let h = height.max(1);
        let needs_alloc = !self
            .glass_scene_copy
            .as_ref()
            .is_some_and(|(cw, ch, _, _, _)| *cw == w && *ch == h);
        if needs_alloc {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-glass-scene-copy"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_COLOR_FORMAT,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.glass_scene_gen = self.glass_scene_gen.wrapping_add(1);
            self.glass_scene_copy = Some((w, h, self.glass_scene_gen, tex, view));
            self.glass_bg_cache = None;
        }
        let (_, _, copy_gen, dst_tex, dst_view) =
            self.glass_scene_copy.as_ref().expect("glass scene copy");
        encoder.copy_texture_to_texture(
            src_hdr.as_image_copy(),
            dst_tex.as_image_copy(),
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let cache_key = (*copy_gen, self.ibl.generation);
        if !self
            .glass_bg_cache
            .as_ref()
            .is_some_and(|(k, _)| *k == cache_key)
        {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-glass-bg"),
                layout: &self.glass_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(dst_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.ibl.prefilter_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.ibl.brdf_lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.ibl.sampler),
                    },
                ],
            });
            self.glass_bg_cache = Some((cache_key, bg));
        }
        self.glass_bg_cache.as_ref().expect("glass bg").1.clone()
    }

    fn load_material_doc(&mut self, world: &World, key: &str) -> Option<MaterialDocument> {
        let decl = world.scene.assets.get(key)?;
        if decl.kind != AssetKind::Material || !Self::is_safe_relative_path(&decl.path) {
            return None;
        }
        let resolved_source = normalize_asset_source(&decl.path);
        self.known_asset_aliases
            .entry(key.to_string())
            .or_default()
            .insert(resolved_source.clone());
        let dep_rev = self.residency_tracker.dependency_revision(&resolved_source);
        let typed_key = TypedAssetKey::new(
            self.project_generation,
            AssetCacheKind::Material,
            &resolved_source,
            0,
            dep_rev,
        );
        let cache_id = typed_key.to_cache_id();
        if let Some(cached) = self.material_docs.get(&cache_id) {
            self.residency_tracker.touch(&typed_key, self.frame_counter);
            return Some(cached.clone());
        }
        if !self
            .residency_tracker
            .can_attempt(&typed_key, self.frame_counter)
        {
            return None;
        }
        let root = self.project_root.as_ref()?;
        let text = match std::fs::read_to_string(root.join(&resolved_source)) {
            Ok(t) => t,
            Err(e) => {
                self.residency_tracker
                    .mark_failed(typed_key, e.to_string(), self.frame_counter);
                return None;
            }
        };
        let doc = match parse_material_json(&text) {
            Ok(d) => d,
            Err(e) => {
                self.residency_tracker
                    .mark_failed(typed_key, e.to_string(), self.frame_counter);
                return None;
            }
        };
        let mut deps = BTreeSet::new();
        for raw_ref in [
            doc.albedo_map.as_deref(),
            doc.normal_map.as_deref(),
            doc.metallic_roughness_map.as_deref(),
            doc.emissive_map.as_deref(),
            doc.ao_map.as_deref(),
            doc.shader.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            deps.insert(raw_ref.to_string());
            if let Some(d) = world.scene.assets.get(raw_ref) {
                deps.insert(normalize_asset_source(&d.path));
            } else {
                deps.insert(normalize_asset_source(raw_ref));
            }
        }
        self.residency_tracker
            .mark_resident(typed_key, text.len() as u64, 0, self.frame_counter);
        self.material_deps.insert(cache_id.clone(), deps);
        self.material_docs.insert(cache_id, doc.clone());
        Some(doc)
    }

    fn resolve_effective_mesh_material<'a>(
        &mut self,
        world: &World,
        mesh: &'a MeshComponent,
    ) -> Cow<'a, MeshComponent> {
        let Some(ref mat_key) = mesh.material else {
            return Cow::Borrowed(mesh);
        };
        let Some(mat) = self.load_material_doc(world, mat_key) else {
            return Cow::Borrowed(mesh);
        };
        let mut eff = mesh.clone();
        if eff.color.is_none() {
            eff.color = mat.base_color;
        }
        if eff.metallic.is_none() {
            eff.metallic = mat.metallic;
        }
        if eff.roughness.is_none() {
            eff.roughness = mat.roughness;
        }
        if eff.normal_scale.is_none() {
            eff.normal_scale = mat.normal_scale;
        }
        if eff.emissive.is_none() {
            eff.emissive = mat.emissive;
        }
        if eff.emissive_strength.is_none() {
            eff.emissive_strength = mat.emissive_strength;
        }
        if eff.albedo_map.is_none() {
            eff.albedo_map = mat.albedo_map;
        }
        if eff.normal_map.is_none() {
            eff.normal_map = mat.normal_map;
        }
        if eff.metallic_roughness_map.is_none() {
            eff.metallic_roughness_map = mat.metallic_roughness_map;
        }
        if eff.emissive_map.is_none() {
            eff.emissive_map = mat.emissive_map;
        }
        if eff.ao_map.is_none() {
            eff.ao_map = mat.ao_map;
        }
        if eff.alpha_mode.is_none() {
            eff.alpha_mode = mat.alpha_mode;
        }
        if eff.alpha_cutoff.is_none() {
            eff.alpha_cutoff = mat.alpha_cutoff;
        }
        if eff.opacity.is_none() {
            eff.opacity = mat.opacity;
        }
        if eff.transmission.is_none() {
            eff.transmission = mat.transmission;
        }
        if eff.ior.is_none() {
            eff.ior = mat.ior;
        }
        if eff.double_sided.is_none() {
            eff.double_sided = mat.double_sided;
        }
        if eff.shader.is_none() {
            eff.shader = mat.shader;
        }
        if !mat.shader_params.is_empty() {
            let mut merged = mat.shader_params;
            for (k, v) in eff.shader_params {
                merged.insert(k, v);
            }
            eff.shader_params = merged;
        }
        Cow::Owned(eff)
    }

    fn upload_vfx_billboards(
        &mut self,
        world: &World,
        cam_eye: Vec3,
        cam_forward: Vec3,
        is_3d: bool,
    ) -> bool {
        if world.vfx.total_particles() == 0 && world.vfx.total_trail_points() < 2 {
            return false;
        }
        let right = cam_forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(cam_forward).normalize_or(Vec3::Y);
        let (mut bb_verts, mut bb_indices) =
            world.vfx.build_billboards(right.to_array(), up.to_array());
        let (tr_verts, tr_indices) = world.vfx.build_trail_quads(cam_eye.to_array(), !is_3d);
        if !tr_verts.is_empty() && !tr_indices.is_empty() {
            let offset = bb_verts.len() as u32;
            bb_verts.extend(tr_verts);
            bb_indices.extend(tr_indices.into_iter().map(|i| i + offset));
        }
        if bb_verts.is_empty() || bb_indices.is_empty() {
            return false;
        }
        let n = (-cam_forward).normalize_or(Vec3::Z).to_array();
        let needs_rebuild = match self.vfx_mesh.as_ref() {
            Some(gm) => bb_verts.len() > gm.vertex_capacity || bb_indices.len() > gm.index_capacity,
            None => true,
        };
        if needs_rebuild {
            let vertex_capacity = bb_verts.len().max(256).next_power_of_two();
            let index_capacity = bb_indices.len().max(384).next_power_of_two();
            let vb = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("__vfx_particles_vb"),
                size: (vertex_capacity * std::mem::size_of::<Vertex3D>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let ib = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("__vfx_particles_ib"),
                size: (index_capacity * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vfx_mesh = Some(GpuDynamicMesh {
                vb,
                ib,
                vertex_capacity,
                index_capacity,
                index_count: 0,
                scratch_verts: Vec::with_capacity(vertex_capacity),
            });
        }
        let gm = self.vfx_mesh.as_mut().expect("vfx mesh initialized");
        gm.scratch_verts.clear();
        gm.scratch_verts.extend(bb_verts.iter().map(|v| Vertex3D {
            pos: v.pos,
            normal: n,
            uv: v.uv,
            color: v.color,
        }));
        self.queue
            .write_buffer(&gm.vb, 0, bytemuck::cast_slice(&gm.scratch_verts));
        self.queue
            .write_buffer(&gm.ib, 0, bytemuck::cast_slice(&bb_indices));
        gm.index_count = bb_indices.len() as u32;
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn build_frame_setup(
        &self,
        world: &World,
        cam: &ResolvedCamera,
        unjittered_vp: Mat4,
        render_w: u32,
        render_h: u32,
        upscaler_active: bool,
        apply_jitter: bool,
        jitter_ndc: [f32; 2],
    ) -> FrameSetup {
        let env = world.scene.meta.environment.as_ref();
        let ambient_rgb = env
            .and_then(|e| e.ambient_color.as_deref())
            .map(parse_hex_color_linear)
            .unwrap_or([0.65, 0.72, 0.85, 1.0]);
        let ambient_i = env.and_then(|e| e.ambient_intensity).unwrap_or(0.42);
        let (fog_rgb, fog_d) = match env.and_then(|e| e.fog.as_ref()) {
            Some(f) => (parse_hex_color_linear(&f.color), f.density.max(0.0)),
            None => ([0.0, 0.0, 0.0, 1.0], 0.0),
        };

        let is_3d = world.scene.meta.space == SceneSpace::ThreeD;
        let standard_only = world.render_profile.as_deref() == Some("standard");
        let allow_hd_features = is_3d && !standard_only;
        let mut shadow_cfg = env.and_then(|e| e.shadows.clone()).unwrap_or_default();
        let mut postfx_cfg = env.and_then(|e| e.post_fx.clone()).unwrap_or_default();
        if !allow_hd_features {
            if let Some(ref mut s) = postfx_cfg.ssao {
                s.enabled = false;
            }
            if let Some(ref mut s) = postfx_cfg.ssr {
                s.enabled = false;
            }
            if let Some(ref mut d) = postfx_cfg.dof {
                d.enabled = false;
            }
            if let Some(ref mut b) = postfx_cfg.bloom {
                b.enabled = false;
            }
            if let Some(ref mut m) = postfx_cfg.motion_blur {
                m.enabled = false;
            }
        }
        let deferred_cfg = if allow_hd_features {
            env.and_then(|e| e.deferred.as_ref()).filter(|c| c.enabled)
        } else {
            None
        };
        let deferred_active = deferred_cfg.is_some();
        let max_lights_limit = deferred_cfg
            .map(|c| c.max_lights.clamp(1, MAX_DEFERRED_LIGHTS as u32) as usize)
            .unwrap_or(MAX_LIGHTS);
        let vg_cfg = if allow_hd_features {
            env.and_then(|e| e.virtual_geometry.clone())
                .filter(|c| c.enabled)
        } else {
            None
        };
        let mut gi_cfg = if allow_hd_features {
            env.and_then(|e| e.gi.clone()).filter(|c| c.enabled)
        } else {
            None
        };
        let mut clouds_cfg = if allow_hd_features {
            env.and_then(|e| e.clouds.clone()).filter(|c| c.enabled)
        } else {
            None
        };
        let mut ocean_cfg = if allow_hd_features {
            env.and_then(|e| e.ocean.clone()).filter(|c| c.enabled)
        } else {
            None
        };
        let mut dxr_cfg = if allow_hd_features {
            env.and_then(|e| e.dxr.clone())
                .filter(|c| c.enabled && c.mode != RayTracingMode::Off)
        } else {
            None
        };

        let mut shadows_allowed = is_3d
            && env
                .and_then(|e| e.shadows.as_ref())
                .map(|s| s.enabled)
                .unwrap_or(true);
        let mut postfx_override_force = false;

        if let Some(ref gfx) = self.graphics_override {
            match gfx.shadow_quality {
                ShadowQuality::Off => {
                    shadow_cfg.enabled = false;
                    shadows_allowed = false;
                }
                ShadowQuality::Low => {
                    shadow_cfg.enabled = true;
                    shadow_cfg.resolution = 512;
                    shadow_cfg.cascades = 1;
                    shadows_allowed = is_3d;
                }
                ShadowQuality::Medium => {
                    shadow_cfg.enabled = true;
                    shadow_cfg.resolution = 1024;
                    shadow_cfg.cascades = 2;
                    shadows_allowed = is_3d;
                }
                ShadowQuality::High => {
                    shadow_cfg.enabled = true;
                    shadow_cfg.resolution = 2048;
                    shadow_cfg.cascades = 3;
                    shadows_allowed = is_3d;
                }
                ShadowQuality::Ultra => {
                    shadow_cfg.enabled = true;
                    shadow_cfg.resolution = 2048;
                    shadow_cfg.cascades = 3;
                    shadow_cfg.softness = shadow_cfg.softness.max(2.0);
                    shadows_allowed = is_3d;
                }
            }
            if allow_hd_features && gfx.ssao {
                postfx_cfg.ssao.get_or_insert_with(Default::default).enabled = true;
            } else if let Some(ref mut s) = postfx_cfg.ssao {
                s.enabled = false;
            }
            if allow_hd_features && gfx.ssr {
                postfx_cfg.ssr.get_or_insert_with(Default::default).enabled = true;
            } else if let Some(ref mut s) = postfx_cfg.ssr {
                s.enabled = false;
            }
            if allow_hd_features && gfx.bloom {
                postfx_cfg
                    .bloom
                    .get_or_insert_with(Default::default)
                    .enabled = true;
            } else if let Some(ref mut b) = postfx_cfg.bloom {
                b.enabled = false;
            }
            if (!allow_hd_features || !gfx.dof)
                && let Some(ref mut d) = postfx_cfg.dof
            {
                d.enabled = false;
            }
            if (!allow_hd_features || !gfx.motion_blur)
                && let Some(ref mut m) = postfx_cfg.motion_blur
            {
                m.enabled = false;
            }
            if !allow_hd_features || !gfx.volumetric_clouds {
                clouds_cfg = None;
            }
            if !allow_hd_features || !gfx.ocean {
                ocean_cfg = None;
            }
            if matches!(
                gfx.quality_preset,
                GraphicsQualityPreset::Low | GraphicsQualityPreset::Medium
            ) {
                gi_cfg = None;
            }
            if gfx.quality_preset == GraphicsQualityPreset::Low {
                shadow_cfg.softness = 0.0;
            } else if gfx.quality_preset == GraphicsQualityPreset::Medium
                && let Some(ref mut s) = postfx_cfg.ssao
            {
                s.samples = s.samples.min(8);
            }
            if allow_hd_features && gfx.ray_tracing != RayTracingMode::Off {
                let mut cfg = env.and_then(|e| e.dxr.clone()).unwrap_or_default();
                cfg.enabled = true;
                cfg.mode = gfx.ray_tracing;
                cfg.shadows = true;
                cfg.reflections = matches!(
                    gfx.ray_tracing,
                    RayTracingMode::Reflections
                        | RayTracingMode::RtxLighting
                        | RayTracingMode::PathTracing
                );
                cfg.gi = matches!(
                    gfx.ray_tracing,
                    RayTracingMode::RtxLighting | RayTracingMode::PathTracing
                );
                dxr_cfg = Some(cfg);
            } else {
                dxr_cfg = None;
            }
            let ssao_on = postfx_cfg.ssao.as_ref().is_some_and(|s| s.enabled);
            let ssr_on = postfx_cfg.ssr.as_ref().is_some_and(|s| s.enabled);
            let bloom_on = postfx_cfg.bloom.as_ref().is_some_and(|b| b.enabled);
            let dof_on = postfx_cfg.dof.as_ref().is_some_and(|d| d.enabled);
            let mb_on = postfx_cfg.motion_blur.as_ref().is_some_and(|m| m.enabled);
            postfx_override_force =
                allow_hd_features && (ssao_on || ssr_on || bloom_on || dof_on || mb_on);
        }

        let dxr_active = self.dxr_supported && dxr_cfg.is_some();
        if dxr_active && let Some(ref cfg) = dxr_cfg {
            // Avoid double-compositing SSR or voxel RT GI when hardware DXR replaces them.
            if matches!(
                cfg.mode,
                RayTracingMode::Reflections
                    | RayTracingMode::RtxLighting
                    | RayTracingMode::PathTracing
            ) && let Some(ref mut ssr) = postfx_cfg.ssr
            {
                ssr.enabled = false;
            }
            if cfg.gi
                || matches!(
                    cfg.mode,
                    RayTracingMode::RtxLighting | RayTracingMode::PathTracing
                )
            {
                gi_cfg = None;
            }
            if cfg.mode == RayTracingMode::PathTracing
                && let Some(ref mut ssao) = postfx_cfg.ssao
            {
                ssao.enabled = false;
            }
        }

        let hd_any_active =
            deferred_active || gi_cfg.is_some() || clouds_cfg.is_some() || ocean_cfg.is_some();
        let postfx_active = if is_3d {
            env.and_then(|e| e.post_fx.as_ref())
                .map(|p| p.enabled)
                .unwrap_or(true)
                || hd_any_active
                || dxr_active
                || upscaler_active
                || postfx_override_force
        } else {
            env.and_then(|e| e.post_fx.as_ref())
                .is_some_and(|p| p.enabled)
                || upscaler_active
        };

        let default_sun_dir = Vec3::new(-0.35, -0.85, -0.45).normalize();
        let mut first_dir_light: Option<(Vec3, [f32; 4])> = None;
        let mut all_lights: Vec<GpuLight> = Vec::with_capacity(max_lights_limit.min(16));
        let mut lights = [GpuLight::zeroed(); MAX_LIGHTS];
        let mut light_count = 0usize;
        let mut dir_shadow: Option<(usize, Vec3)> = None;
        let mut spot_candidates: Vec<(usize, Vec3, Vec3, f32, f32, f32)> = Vec::new();
        let mut point_candidate: Option<(usize, Vec3, f32, f32)> = None;
        for ent in world.entities.values() {
            if !ent.alive || light_count >= max_lights_limit {
                continue;
            }
            if let Some(Component::Light(l)) = ent.components.get("light") {
                let kind_f = match l.kind {
                    LightKind::Directional => 0.0,
                    LightKind::Point => 1.0,
                    LightKind::Spot => 2.0,
                };
                let col = parse_hex_color_linear(&l.color);
                let q = Quat::from_xyzw(
                    ent.world_transform.rotation[0],
                    ent.world_transform.rotation[1],
                    ent.world_transform.rotation[2],
                    ent.world_transform.rotation[3],
                );
                let q = if q.length_squared() > 1e-6 {
                    q.normalize()
                } else {
                    Quat::IDENTITY
                };
                // Preserve historical angled sun default / downward spot default when unrotated.
                let dir = match l.kind {
                    LightKind::Directional => {
                        if q.dot(Quat::IDENTITY).abs() < 0.9999 {
                            (q * Vec3::NEG_Z).normalize_or(default_sun_dir)
                        } else {
                            default_sun_dir
                        }
                    }
                    LightKind::Spot => {
                        if q.dot(Quat::IDENTITY).abs() < 0.9999 {
                            (q * Vec3::NEG_Z).normalize_or(Vec3::NEG_Y)
                        } else {
                            Vec3::NEG_Y
                        }
                    }
                    LightKind::Point => Vec3::NEG_Y,
                };
                if l.kind == LightKind::Directional && first_dir_light.is_none() {
                    first_dir_light = Some((dir, [col[0], col[1], col[2], l.intensity]));
                }
                let pos = Vec3::from_array(ent.world_transform.position);
                let range = l.range.unwrap_or(25.0).max(1.0);
                let outer_rad = l.angle_deg.unwrap_or(35.0).to_radians();
                if shadows_allowed && l.cast_shadow {
                    match l.kind {
                        LightKind::Directional if dir_shadow.is_none() => {
                            dir_shadow = Some((light_count, dir));
                        }
                        LightKind::Spot => {
                            spot_candidates.push((
                                light_count,
                                pos,
                                dir,
                                outer_rad,
                                range,
                                l.intensity,
                            ));
                        }
                        LightKind::Point => {
                            let replace = point_candidate
                                .map(|(_, _, _, best_i)| l.intensity > best_i)
                                .unwrap_or(true);
                            if replace {
                                point_candidate = Some((light_count, pos, range, l.intensity));
                            }
                        }
                        _ => {}
                    }
                }
                let gpu_l = GpuLight {
                    pos_kind: [pos.x, pos.y, pos.z, kind_f],
                    dir_range: [dir.x, dir.y, dir.z, range],
                    color_intensity: [col[0], col[1], col[2], l.intensity],
                    spot_pad: [outer_rad.cos(), 0.0, 0.0, 0.0],
                };
                if light_count < MAX_LIGHTS {
                    lights[light_count] = gpu_l;
                }
                all_lights.push(gpu_l);
                light_count += 1;
            }
        }
        if light_count == 0 {
            let sun = GpuLight {
                pos_kind: [0.0, 10.0, 0.0, 0.0],
                dir_range: [
                    default_sun_dir.x,
                    default_sun_dir.y,
                    default_sun_dir.z,
                    100.0,
                ],
                color_intensity: [1.0, 0.96, 0.9, 2.0],
                spot_pad: [0.0; 4],
            };
            lights[0] = sun;
            all_lights.push(sun);
            light_count = 1;
        }
        let fwd_light_count = light_count.min(MAX_LIGHTS) as u32;

        let res = shadow_cfg.resolution.clamp(128, 2048);
        let bias = shadow_cfg.bias.max(0.0);
        let normal_bias = shadow_cfg.normal_bias.max(0.0);
        let softness = shadow_cfg.softness.max(0.0);
        let strength = shadow_cfg.strength.clamp(0.0, 1.0);
        let texel_step = 1.0 / res as f32;

        let sky_rgba = env
            .and_then(|e| e.sky_color.as_deref())
            .map(parse_hex_color_linear)
            .unwrap_or([0.04, 0.06, 0.11, 1.0]);
        let sky_color = [sky_rgba[0], sky_rgba[1], sky_rgba[2]];
        let sun_dir_to_sun = first_dir_light
            .map(|(d, _)| -d)
            .unwrap_or(Vec3::new(0.45, 0.72, 0.52))
            .normalize_or(Vec3::new(0.45, 0.72, 0.52).normalize());
        let sun_color_intensity = first_dir_light
            .map(|(_, c)| c)
            .unwrap_or([1.0, 0.96, 0.9, 2.0]);
        let ibl_cfg = if is_3d {
            env.and_then(|e| e.ibl.clone())
        } else {
            None
        };
        let ibl_enabled = ibl_cfg.as_ref().is_some_and(|c| c.enabled);
        let draw_skybox = ibl_cfg.as_ref().is_some_and(|c| c.enabled && c.skybox);
        let ibl_params = if let Some(ref cfg) = ibl_cfg
            && ibl_enabled
        {
            let rad = cfg.rotation_deg.to_radians();
            [
                cfg.intensity.max(0.0),
                IBL_MAX_PREFILTER_LOD,
                rad.cos(),
                rad.sin(),
            ]
        } else {
            [0.0, IBL_MAX_PREFILTER_LOD, 1.0, 0.0]
        };

        let mut shadow_uniforms = ShadowUniforms::zeroed();
        shadow_uniforms.dir_meta = [0.0, res as f32, bias, normal_bias];
        shadow_uniforms.dir_extra = [strength, texel_step, softness, 0.0];
        shadow_uniforms.ibl_params = ibl_params;
        let mut shadow_slices = [ShadowPassSlice::zeroed(); SHADOW_LAYER_COUNT as usize];
        let mut shadow_active_layers = [false; SHADOW_LAYER_COUNT as usize];
        let mut any_shadow_active = false;

        let (dir_enabled, shadow_light_idx, light_view_proj, shadow_params, shadow_strength) =
            if let Some((idx, dir)) = dir_shadow {
                let (csm_mats, csm_splits, cascade_count) =
                    compute_csm_cascades(cam, dir, &shadow_cfg, res);
                shadow_uniforms.csm_splits = csm_splits;
                shadow_uniforms.dir_meta[0] = cascade_count as f32;
                for c in 0..3 {
                    let cols = csm_mats[c].to_cols_array_2d();
                    shadow_uniforms.csm_view_proj[c] = cols;
                    if c < cascade_count as usize {
                        shadow_slices[SHADOW_LAYER_CSM_START + c].view_proj = cols;
                        shadow_active_layers[SHADOW_LAYER_CSM_START + c] = true;
                    }
                }
                any_shadow_active = true;
                let params = [1.0, bias, normal_bias, texel_step * softness];
                (true, idx, csm_mats[0], params, strength)
            } else {
                (false, 0, Mat4::IDENTITY, [0.0, 0.0, 0.0, texel_step], 0.0)
            };

        spot_candidates.sort_by(|a, b| b.5.total_cmp(&a.5).then_with(|| a.0.cmp(&b.0)));
        for (slot, (l_idx, pos, dir, outer_rad, range, _intensity)) in
            spot_candidates.into_iter().take(2).enumerate()
        {
            let vp = compute_spot_view_proj(pos, dir, outer_rad, range);
            let cols = vp.to_cols_array_2d();
            shadow_uniforms.spot_view_proj[slot] = cols;
            shadow_uniforms.spot_meta[slot] = [1.0, l_idx as f32, 0.0002, strength];
            shadow_slices[SHADOW_LAYER_SPOT_START + slot].view_proj = cols;
            shadow_active_layers[SHADOW_LAYER_SPOT_START + slot] = true;
            any_shadow_active = true;
        }

        if let Some((l_idx, pos, range, _intensity)) = point_candidate {
            let faces = compute_point_face_view_projs(pos, range);
            for (face, vp) in faces.into_iter().enumerate() {
                let cols = vp.to_cols_array_2d();
                shadow_uniforms.point_view_proj[face] = cols;
                shadow_slices[SHADOW_LAYER_POINT_START + face].view_proj = cols;
                shadow_active_layers[SHADOW_LAYER_POINT_START + face] = true;
            }
            shadow_uniforms.point_meta = [1.0, l_idx as f32, 0.0002, strength];
            shadow_uniforms.point_pos_range = [pos.x, pos.y, pos.z, range];
            any_shadow_active = true;
        }

        let _ = dir_enabled;
        let time_s = world.clock.sim_time as f32;
        let uniforms = FrameUniforms {
            view_proj: cam.view_proj.to_cols_array_2d(),
            camera_pos: [cam.basis.eye[0], cam.basis.eye[1], cam.basis.eye[2], 1.0],
            camera_fwd: [cam.forward.x, cam.forward.y, cam.forward.z, 0.0],
            ambient: [ambient_rgb[0], ambient_rgb[1], ambient_rgb[2], ambient_i],
            fog_color_density: [fog_rgb[0], fog_rgb[1], fog_rgb[2], fog_d],
            light_count_pad: [fwd_light_count, 0, 0, 0],
            time_params: [
                time_s,
                world.clock.fixed_dt as f32,
                world.clock.tick as f32,
                0.0,
            ],
            lights,
            light_view_proj: light_view_proj.to_cols_array_2d(),
            shadow_params,
            shadow_extra: [
                shadow_strength,
                shadow_light_idx as f32,
                if postfx_active { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        FrameSetup {
            uniforms,
            all_lights,
            shadow_light_idx: shadow_light_idx as u32,
            shadow_uniforms,
            shadow_slices,
            shadow_active_layers,
            shadow_active: any_shadow_active,
            shadow_cfg,
            postfx_active,
            postfx_cfg,
            deferred_active,
            vg_cfg,
            gi_cfg,
            clouds_cfg,
            ocean_cfg,
            dxr_cfg,
            ibl_cfg,
            draw_skybox,
            sky_color,
            ambient_color: [ambient_rgb[0], ambient_rgb[1], ambient_rgb[2]],
            ambient_intensity: ambient_i,
            has_sun: first_dir_light.is_some(),
            sun_dir_to_sun,
            sun_color_intensity,
            time_s,
            fog_color_density: [fog_rgb[0], fog_rgb[1], fog_rgb[2], fog_d],
            view_proj: unjittered_vp,
            camera_view: cam.view,
            camera_proj: cam.proj,
            camera_pos: cam.basis.eye,
            camera_up: cam.basis.up,
            camera_right: cam
                .forward
                .cross(Vec3::from_array(cam.basis.up))
                .normalize_or(Vec3::X)
                .to_array(),
            camera_fwd: cam.forward,
            camera_near: cam.basis.near,
            camera_far: cam.basis.far,
            camera_ortho: cam.basis.projection == "orthographic",
            fov_rad: cam.basis.fov_deg.to_radians(),
            upscaler_active,
            apply_jitter,
            jitter_ndc,
            fxaa_enabled: is_3d
                && !standard_only
                && !upscaler_active
                && self
                    .graphics_override
                    .as_ref()
                    .map(|g| g.anti_aliasing)
                    .unwrap_or(zulvox_contract::AntiAliasingMode::Fxaa)
                    == zulvox_contract::AntiAliasingMode::Fxaa,
            render_w,
            render_h,
        }
    }

    fn matrices_differ(a: Mat4, b: Mat4) -> bool {
        let ac = a.to_cols_array();
        let bc = b.to_cols_array();
        ac.iter().zip(bc.iter()).any(|(x, y)| (x - y).abs() > 1e-5)
    }

    fn resolve_prev_view_proj(
        &self,
        world: &World,
        width: u32,
        height: u32,
        override_cam: Option<&CameraOverride>,
        curr_vp: Mat4,
    ) -> Mat4 {
        if let Some(prev) = self.prev_view_proj
            && Self::matrices_differ(prev, curr_vp)
        {
            return prev;
        }
        let sim_prev = resolve_camera(world, width, height, 0.0, override_cam).view_proj;
        if Self::matrices_differ(sim_prev, curr_vp) {
            sim_prev
        } else {
            curr_vp
        }
    }

    fn prepare_ibl_and_group3(
        &mut self,
        world: &World,
        setup: &FrameSetup,
        color_format: wgpu::TextureFormat,
    ) {
        if let Some(ref cfg) = setup.ibl_cfg
            && cfg.enabled
        {
            if let Some(ref raw_env) = cfg.environment_map
                && let Some(decl) = world.scene.assets.get(raw_env)
            {
                self.known_asset_aliases
                    .entry(raw_env.clone())
                    .or_default()
                    .insert(normalize_asset_source(&decl.path));
            }
            self.ibl.ensure_cubemap(
                &self.device,
                &self.queue,
                cfg,
                setup.sky_color,
                setup.sun_dir_to_sun,
                self.project_root.as_deref(),
                &world.scene.assets,
            );
        }
        let probe_inputs: Vec<ActiveProbeInput<'_>> =
            if world.scene.meta.space == SceneSpace::ThreeD {
                world
                    .entities
                    .iter()
                    .filter_map(|(id, ent)| {
                        if !ent.alive {
                            return None;
                        }
                        if let Some(Component::ReflectionProbe(p)) =
                            ent.components.get("reflectionProbe")
                            && p.enabled
                        {
                            Some(ActiveProbeInput {
                                id: id.as_str(),
                                position: ent.world_transform.position,
                                rotation: ent.world_transform.rotation,
                                probe: p,
                            })
                        } else {
                            None
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
        self.probes.update(
            &self.queue,
            probe_inputs,
            setup.sky_color,
            setup.sun_dir_to_sun,
        );
        let key = (
            self.shadow_resources.generation,
            self.ibl.generation,
            self.probes.generation,
        );
        if !self
            .group3_cache
            .as_ref()
            .is_some_and(|(cached_key, _)| *cached_key == key)
        {
            let bg = self
                .shadow_resources
                .create_bind_group(&self.device, &self.ibl, &self.probes);
            self.group3_cache = Some((key, bg));
        }
        if setup.draw_skybox {
            self.skybox.ensure_pipeline(&self.device, color_format);
            self.skybox.ensure_bind_group(&self.device, &self.ibl);
            self.skybox.upload_uniforms(
                &self.queue,
                setup.view_proj,
                setup.camera_pos,
                setup.shadow_uniforms.ibl_params,
                setup.fog_color_density,
            );
        }
    }

    pub fn sync_scene_generation(&mut self, scene_generation: u64) {
        if scene_generation != self.last_scene_generation {
            self.foliage_cache.clear();
            self.meshes.retain(|k, _| {
                !k.starts_with("terrain:")
                    && !k.starts_with("tilemap:")
                    && !k.starts_with("sprite:")
            });
            self.skinned_meshes.clear();
            self.material_bgs.clear();
            self.group3_cache = None;
            self.glass_scene_gen = 0;
            self.glass_bg_cache = None;
            self.prev_view_proj = None;
            self.upscaler.reset_history();
            self.last_scene_generation = scene_generation;
        }
    }

    fn resolve_shader_cache_ref(
        &mut self,
        world: &World,
        shader_key: Option<&str>,
    ) -> (Option<String>, Option<String>) {
        let Some(raw) = shader_key else {
            return (None, None);
        };
        let Some(decl) = world.scene.assets.get(raw) else {
            return (None, None);
        };
        if decl.kind != AssetKind::Shader || !Self::is_safe_relative_path(&decl.path) {
            return (None, None);
        }
        let resolved_source = normalize_asset_source(&decl.path);
        self.known_asset_aliases
            .entry(raw.to_string())
            .or_default()
            .insert(resolved_source.clone());
        let dep_rev = self.residency_tracker.dependency_revision(&resolved_source);
        let cache_id = TypedAssetKey::new(
            self.project_generation,
            AssetCacheKind::Shader,
            &resolved_source,
            0,
            dep_rev,
        )
        .to_cache_id();
        (Some(cache_id), Some(resolved_source))
    }

    fn prepare_draws(
        &mut self,
        world: &World,
        alpha: f32,
        cam: &ResolvedCamera,
        viewport_h: u32,
        ui_scale: f32,
    ) -> (Vec<DrawItem>, Vec<Option<String>>) {
        self.sync_scene_generation(world.scene_generation);
        let snap_step = cam.snap_step;
        let cam_planes = extract_frustum_planes(cam.view_proj);
        let mut id_to_entity: Vec<Option<String>> = vec![None];
        let mut items = Vec::new();
        let mut world_mat_cache: HashMap<String, Mat4> = HashMap::new();
        let mut lights_2d: Vec<GpuLight2d> = Vec::new();
        let mut occluders_2d: Vec<GpuOccluder2d> = Vec::new();
        let sim_time = (world.clock.tick as f32 + alpha.clamp(0.0, 1.0))
            / (world.clock.tick_rate.max(1) as f32);
        let cam_xy = Vec2::new(cam.basis.eye[0], cam.basis.eye[1]);
        let ortho_half_w =
            if cam.basis.projection == "orthographic" && cam.proj.x_axis.x.abs() > 1e-6 {
                1.0 / cam.proj.x_axis.x.abs()
            } else {
                16.0
            };
        let ortho_half_h =
            if cam.basis.projection == "orthographic" && cam.proj.y_axis.y.abs() > 1e-6 {
                1.0 / cam.proj.y_axis.y.abs()
            } else {
                9.0
            };

        // Pre-resolve skeletal bone socket world transforms (`v3.0.0`, `GAP-G4`).
        let mut socket_transforms: BTreeMap<String, Mat4> = BTreeMap::new();
        let socket_entries: Vec<(String, zulvox_contract::BoneSocketComponent)> = world
            .entities
            .iter()
            .filter_map(|(sid, sent)| {
                if !sent.alive || !sent.visible {
                    return None;
                }
                match sent.components.get("boneSocket") {
                    Some(Component::BoneSocket(sock)) if sock.enabled => {
                        Some((sid.clone(), sock.clone()))
                    }
                    _ => None,
                }
            })
            .collect();
        for (sid, sock) in socket_entries {
            let Some(tent) = world.entities.get(&sock.target_entity) else {
                continue;
            };
            if !tent.alive {
                continue;
            }
            let (tp, tr, ts) = interpolate_transform(&tent.prev_transform, &tent.transform, alpha);
            let t_parent = match tent.parent.as_deref() {
                Some(pid) if !pid.is_empty() && world.entities.contains_key(pid) => {
                    let mut visiting = Vec::with_capacity(8);
                    visiting.push(tent.id.as_str());
                    resolve_interpolated_world_matrix(
                        world,
                        pid,
                        alpha,
                        &mut world_mat_cache,
                        &mut visiting,
                    )
                }
                _ => Mat4::IDENTITY,
            };
            let target_mat = t_parent * Mat4::from_scale_rotation_translation(ts, tr, tp);
            let mut bone_mat = Mat4::IDENTITY;
            if let Some(Component::Mesh(tmesh)) = tent.components.get("mesh")
                && let Some(MeshAssetRef::Skinned(asset_key)) =
                    self.ensure_mesh_asset(world, &tmesh.asset)
                && let Some(asset) = self.skinned_assets.get(&asset_key)
            {
                let mut pose = if let Some(Component::Animator(anim)) =
                    tent.components.get("animator")
                    && let Some(ref gkey) = anim.graph
                    && let Some(graph) = world.anim_graph(gkey)
                    && let Some(ref gs) = tent.anim_graph_state
                {
                    zulvox_anim::evaluate_anim_graph_pose(asset, graph, gs)
                } else {
                    let (clip_name, time_s, looped) = match tent.components.get("animator") {
                        Some(Component::Animator(anim)) => {
                            let req = tent.anim_clip.as_deref().unwrap_or(anim.clip.as_str());
                            let res = resolve_anim_clip_name(asset, req);
                            (
                                res,
                                tent.anim_time,
                                tent.anim_loop_override.unwrap_or(anim.looped),
                            )
                        }
                        _ => {
                            let req = tent.anim_clip.as_deref().unwrap_or("idle");
                            let res = resolve_anim_clip_name(asset, req);
                            (res, tent.anim_time, tent.anim_loop_override.unwrap_or(true))
                        }
                    };
                    let curr_pose = zulvox_anim::evaluate_clip(asset, clip_name, time_s, looped);
                    if let Some(ref prev_clip) = tent.anim_prev_clip
                        && tent.anim_blend_duration > 1e-5
                        && tent.anim_blend_elapsed < tent.anim_blend_duration
                    {
                        let prev_res = resolve_anim_clip_name(asset, prev_clip);
                        let prev_pose = zulvox_anim::evaluate_clip(
                            asset,
                            prev_res,
                            tent.anim_prev_time,
                            looped,
                        );
                        let factor =
                            (tent.anim_blend_elapsed / tent.anim_blend_duration).clamp(0.0, 1.0);
                        zulvox_anim::blend_poses(&prev_pose, &curr_pose, factor)
                    } else {
                        curr_pose
                    }
                };
                if let Some(Component::Animator(anim)) = tent.components.get("animator") {
                    for chain in &anim.ik_chains {
                        let ov = tent.ik_overrides.get(&chain.name);
                        zulvox_anim::solve_two_bone_ik(asset, &mut pose, target_mat, chain, ov);
                    }
                }
                if let Some(ref hr) = tent.hit_reaction {
                    zulvox_anim::apply_hit_reaction(asset, &mut pose, hr);
                }
                if let Some(jm) = zulvox_anim::joint_world_transform(asset, &pose, &sock.bone) {
                    bone_mat = jm;
                }
            }
            let local_rot = Quat::from_euler(
                glam::EulerRot::XYZ,
                sock.rotation_euler_deg[0].to_radians(),
                sock.rotation_euler_deg[1].to_radians(),
                sock.rotation_euler_deg[2].to_radians(),
            );
            let local_mat = Mat4::from_scale_rotation_translation(
                Vec3::from_array(sock.scale),
                local_rot,
                Vec3::from_array(sock.offset),
            );
            socket_transforms.insert(sid, target_mat * bone_mat * local_mat);
        }

        for (eid, ent) in &world.entities {
            if !ent.alive {
                continue;
            }
            if let Some(Component::Light2d(l2d)) = ent.components.get("light2d")
                && lights_2d.len() < MAX_LIGHTS_2D
            {
                let (lp, _, _) = interpolate_transform(&ent.prev_transform, &ent.transform, alpha);
                let lpos = match ent.parent.as_deref() {
                    Some(pid) if !pid.is_empty() && world.entities.contains_key(pid) => {
                        let mut visiting = Vec::with_capacity(8);
                        visiting.push(eid.as_str());
                        let pmat = resolve_interpolated_world_matrix(
                            world,
                            pid,
                            alpha,
                            &mut world_mat_cache,
                            &mut visiting,
                        );
                        pmat.transform_point3(lp).to_array()
                    }
                    _ => lp.to_array(),
                };
                lights_2d.push(GpuLight2d::from_component(lpos, l2d));
            }
            if !ent.visible {
                continue;
            }
            let (local_pos, local_rot, local_scale) =
                interpolate_transform(&ent.prev_transform, &ent.transform, alpha);
            let parent_mat = match ent.parent.as_deref() {
                Some(pid) if !pid.is_empty() && world.entities.contains_key(pid) => {
                    let mut visiting = Vec::with_capacity(8);
                    visiting.push(eid.as_str());
                    resolve_interpolated_world_matrix(
                        world,
                        pid,
                        alpha,
                        &mut world_mat_cache,
                        &mut visiting,
                    )
                }
                _ => Mat4::IDENTITY,
            };
            let world_mat = if let Some(sock_mat) = socket_transforms.get(eid) {
                *sock_mat
            } else {
                parent_mat
                    * Mat4::from_scale_rotation_translation(local_scale, local_rot, local_pos)
            };
            let (w_scale, w_rot, w_pos) = world_mat.to_scale_rotation_translation();
            let (mut pos, rot, scale) = (w_pos, w_rot, w_scale);
            if let Some(step) = snap_step
                && (ent.components.contains_key("tilemap") || ent.components.contains_key("sprite"))
            {
                pos.x = (pos.x / step).round() * step;
                pos.y = (pos.y / step).round() * step;
            }
            let col_comp = match ent.components.get("collider") {
                Some(Component::Collider(c)) => Some(c),
                _ => None,
            };

            let mut pick_id_assigned: Option<u32> = None;
            let mut ensure_pick_id = || -> u32 {
                if let Some(id) = pick_id_assigned {
                    return id;
                }
                let next = id_to_entity.len() as u32;
                id_to_entity.push(Some(eid.clone()));
                pick_id_assigned = Some(next);
                next
            };

            if let Some(Component::Mesh(raw_mesh)) = ent.components.get("mesh")
                && let Some(asset_ref) = self.ensure_mesh_asset(world, &raw_mesh.asset)
            {
                let mesh = self.resolve_effective_mesh_material(world, raw_mesh);
                let vis_scale = collider_visual_scale(&mesh.asset, col_comp, scale);
                let model = if let Some(sock_mat) = socket_transforms.get(eid) {
                    if vis_scale == scale {
                        *sock_mat
                    } else {
                        Mat4::from_scale_rotation_translation(vis_scale, rot, pos)
                    }
                } else {
                    parent_mat
                        * Mat4::from_scale_rotation_translation(
                            collider_visual_scale(&mesh.asset, col_comp, local_scale),
                            local_rot,
                            local_pos,
                        )
                };
                let normal_mat = model.inverse().transpose();
                let (custom_shader_key, custom_shader_source) =
                    self.resolve_shader_cache_ref(world, mesh.shader.as_deref());
                let custom_params = if custom_shader_key.is_some() {
                    pack_shader_params(&mesh.shader_params)
                } else {
                    [[0.0; 4]; 4]
                };
                let cam_eye = Vec3::from_array(cam.basis.eye);
                let cam_dist_sq = (model.w_axis.truncate() - cam_eye).length_squared();
                let mesh_alpha_override = mesh.alpha_mode.map(|m| match m {
                    AlphaMode::Opaque => 0u8,
                    AlphaMode::Mask => 1u8,
                    AlphaMode::Blend => 2u8,
                });
                let opacity = mesh.opacity.unwrap_or(1.0).clamp(0.0, 1.0);
                match asset_ref {
                    MeshAssetRef::Static(mesh_key) => {
                        let static_keys = vec![mesh_key];
                        for mesh_key in static_keys {
                            let (
                                mesh_base_color,
                                mesh_metallic,
                                mesh_roughness,
                                mesh_normal_scale,
                                mesh_emissive_factor,
                                mesh_emissive_strength,
                                m_alpha_mode,
                                m_alpha_cutoff,
                                m_double_sided,
                                m_transmission,
                                m_ior,
                                emb_albedo,
                                emb_normal,
                                emb_mr,
                                emb_emissive,
                                emb_ao,
                                local_aabb,
                            ) = {
                                let gpu_m = &self.meshes[&mesh_key];
                                (
                                    gpu_m.base_color,
                                    gpu_m.metallic,
                                    gpu_m.roughness,
                                    gpu_m.normal_scale,
                                    gpu_m.emissive_factor,
                                    gpu_m.emissive_strength,
                                    gpu_m.alpha_mode,
                                    gpu_m.alpha_cutoff,
                                    gpu_m.double_sided,
                                    gpu_m.transmission,
                                    gpu_m.ior,
                                    gpu_m.texture_key.clone(),
                                    gpu_m.normal_key.clone(),
                                    gpu_m.mr_key.clone(),
                                    gpu_m.emissive_key.clone(),
                                    gpu_m.ao_key.clone(),
                                    gpu_m.local_aabb,
                                )
                            };
                            let ext_albedo =
                                self.resolve_mesh_map(world, mesh.albedo_map.as_deref(), true);
                            let ext_normal =
                                self.resolve_mesh_map(world, mesh.normal_map.as_deref(), false);
                            let ext_mr = self.resolve_mesh_map(
                                world,
                                mesh.metallic_roughness_map.as_deref(),
                                false,
                            );
                            let ext_emissive =
                                self.resolve_mesh_map(world, mesh.emissive_map.as_deref(), true);
                            let ext_ao =
                                self.resolve_mesh_map(world, mesh.ao_map.as_deref(), false);

                            let albedo_opt = ext_albedo.or(emb_albedo);
                            let normal_opt = ext_normal.or(emb_normal);
                            let mr_opt = ext_mr.or(emb_mr);
                            let emissive_opt = ext_emissive.or(emb_emissive);
                            let ao_opt = ext_ao.or(emb_ao);

                            let mut base_color = mesh
                                .color
                                .as_deref()
                                .map(parse_hex_color_linear)
                                .unwrap_or(mesh_base_color);
                            base_color[3] *= opacity;
                            let transmission =
                                mesh.transmission.unwrap_or(m_transmission).clamp(0.0, 1.0);
                            let ior = mesh.ior.unwrap_or(m_ior).clamp(1.0, 3.0);
                            let double_sided = mesh.double_sided.unwrap_or(m_double_sided);
                            let alpha_cutoff =
                                mesh.alpha_cutoff.unwrap_or(m_alpha_cutoff).clamp(0.0, 1.0);
                            let mut alpha_mode = mesh_alpha_override.unwrap_or(m_alpha_mode);
                            if alpha_mode == 0 && (base_color[3] < 0.999 || transmission > 0.01) {
                                alpha_mode = 2;
                            }
                            let is_translucent_3d = alpha_mode == 2 || transmission > 0.01;
                            let (pad_z, pad_w) = pack_material_pad(
                                alpha_mode,
                                alpha_cutoff,
                                double_sided,
                                transmission,
                                ior,
                            );

                            let metallic = mesh.metallic.unwrap_or(mesh_metallic).clamp(0.0, 1.0);
                            let roughness =
                                mesh.roughness.unwrap_or(mesh_roughness).clamp(0.05, 1.0);
                            let normal_scale = mesh.normal_scale.unwrap_or(mesh_normal_scale);
                            let mut em_rgb = mesh
                                .emissive
                                .as_deref()
                                .map(|h| {
                                    let c = parse_hex_color_linear(h);
                                    [c[0], c[1], c[2]]
                                })
                                .unwrap_or(mesh_emissive_factor);
                            if emissive_opt.is_some()
                                && mesh.emissive.is_none()
                                && mesh_emissive_factor == [0.0, 0.0, 0.0]
                            {
                                em_rgb = [1.0, 1.0, 1.0];
                            }
                            let em_strength = mesh
                                .emissive_strength
                                .unwrap_or(mesh_emissive_strength)
                                .max(0.0);
                            let emissive_factor = [
                                em_rgb[0] * em_strength,
                                em_rgb[1] * em_strength,
                                em_rgb[2] * em_strength,
                                normal_scale,
                            ];
                            let map_flags = [
                                if normal_opt.is_some() { 1.0 } else { 0.0 },
                                if mr_opt.is_some() { 1.0 } else { 0.0 },
                                if emissive_opt.is_some() { 1.0 } else { 0.0 },
                                if ao_opt.is_some() { 1.0 } else { 0.0 },
                            ];
                            let use_tex = if albedo_opt.is_some() { 1.0 } else { 0.0 };
                            let material_key = MaterialKey {
                                albedo: albedo_opt.unwrap_or_else(|| "__white".to_string()),
                                normal: normal_opt.unwrap_or_else(|| "__flat_normal".to_string()),
                                mr: mr_opt.unwrap_or_else(|| "__white_linear".to_string()),
                                emissive: emissive_opt.unwrap_or_else(|| "__black".to_string()),
                                ao: ao_opt.unwrap_or_else(|| "__white_linear".to_string()),
                                nearest: false,
                            };
                            let pid = ensure_pick_id();
                            let world_aabb =
                                local_aabb.map(|(mn, mx)| transform_aabb(model, mn, mx));
                            let in_camera_frustum = world_aabb
                                .is_none_or(|(mn, mx)| aabb_in_frustum(mn, mx, &cam_planes));
                            items.push(DrawItem {
                                uniform: DrawUniform {
                                    model: model.to_cols_array_2d(),
                                    normal_mat: normal_mat.to_cols_array_2d(),
                                    base_color,
                                    pbr_flags: [metallic, roughness, 0.0, use_tex],
                                    entity_id_pad: [
                                        pid,
                                        u32::from(mesh.receive_shadow),
                                        pad_z,
                                        pad_w,
                                    ],
                                    custom_params,
                                    emissive_factor,
                                    map_flags,
                                },
                                buffer: DrawBuffer::Static(mesh_key),
                                material_key,
                                custom_shader_key: custom_shader_key.clone(),
                                custom_shader_source: custom_shader_source.clone(),
                                is_alpha_2d: false,
                                is_unlit_2d: false,
                                is_lit_2d: false,
                                is_translucent_3d,
                                double_sided,
                                transmission,
                                cam_dist_sq,
                                cast_shadow: mesh.cast_shadow && !is_translucent_3d,
                                sort_key: (0, 0, eid.clone()),
                                world_aabb,
                                in_camera_frustum,
                            });
                        }
                    }
                    MeshAssetRef::StaticMulti(static_keys) => {
                        for mesh_key in static_keys {
                            let (
                                mesh_base_color,
                                mesh_metallic,
                                mesh_roughness,
                                mesh_normal_scale,
                                mesh_emissive_factor,
                                mesh_emissive_strength,
                                m_alpha_mode,
                                m_alpha_cutoff,
                                m_double_sided,
                                m_transmission,
                                m_ior,
                                emb_albedo,
                                emb_normal,
                                emb_mr,
                                emb_emissive,
                                emb_ao,
                                local_aabb,
                            ) = {
                                let gpu_m = &self.meshes[&mesh_key];
                                (
                                    gpu_m.base_color,
                                    gpu_m.metallic,
                                    gpu_m.roughness,
                                    gpu_m.normal_scale,
                                    gpu_m.emissive_factor,
                                    gpu_m.emissive_strength,
                                    gpu_m.alpha_mode,
                                    gpu_m.alpha_cutoff,
                                    gpu_m.double_sided,
                                    gpu_m.transmission,
                                    gpu_m.ior,
                                    gpu_m.texture_key.clone(),
                                    gpu_m.normal_key.clone(),
                                    gpu_m.mr_key.clone(),
                                    gpu_m.emissive_key.clone(),
                                    gpu_m.ao_key.clone(),
                                    gpu_m.local_aabb,
                                )
                            };
                            let ext_albedo =
                                self.resolve_mesh_map(world, mesh.albedo_map.as_deref(), true);
                            let ext_normal =
                                self.resolve_mesh_map(world, mesh.normal_map.as_deref(), false);
                            let ext_mr = self.resolve_mesh_map(
                                world,
                                mesh.metallic_roughness_map.as_deref(),
                                false,
                            );
                            let ext_emissive =
                                self.resolve_mesh_map(world, mesh.emissive_map.as_deref(), true);
                            let ext_ao =
                                self.resolve_mesh_map(world, mesh.ao_map.as_deref(), false);

                            let albedo_opt = ext_albedo.or(emb_albedo);
                            let normal_opt = ext_normal.or(emb_normal);
                            let mr_opt = ext_mr.or(emb_mr);
                            let emissive_opt = ext_emissive.or(emb_emissive);
                            let ao_opt = ext_ao.or(emb_ao);

                            let mut base_color = mesh
                                .color
                                .as_deref()
                                .map(parse_hex_color_linear)
                                .unwrap_or(mesh_base_color);
                            base_color[3] *= opacity;
                            let transmission =
                                mesh.transmission.unwrap_or(m_transmission).clamp(0.0, 1.0);
                            let ior = mesh.ior.unwrap_or(m_ior).clamp(1.0, 3.0);
                            let double_sided = mesh.double_sided.unwrap_or(m_double_sided);
                            let alpha_cutoff =
                                mesh.alpha_cutoff.unwrap_or(m_alpha_cutoff).clamp(0.0, 1.0);
                            let mut alpha_mode = mesh_alpha_override.unwrap_or(m_alpha_mode);
                            if alpha_mode == 0 && (base_color[3] < 0.999 || transmission > 0.01) {
                                alpha_mode = 2;
                            }
                            let is_translucent_3d = alpha_mode == 2 || transmission > 0.01;
                            let (pad_z, pad_w) = pack_material_pad(
                                alpha_mode,
                                alpha_cutoff,
                                double_sided,
                                transmission,
                                ior,
                            );

                            let metallic = mesh.metallic.unwrap_or(mesh_metallic).clamp(0.0, 1.0);
                            let roughness =
                                mesh.roughness.unwrap_or(mesh_roughness).clamp(0.05, 1.0);
                            let normal_scale = mesh.normal_scale.unwrap_or(mesh_normal_scale);
                            let mut em_rgb = mesh
                                .emissive
                                .as_deref()
                                .map(|h| {
                                    let c = parse_hex_color_linear(h);
                                    [c[0], c[1], c[2]]
                                })
                                .unwrap_or(mesh_emissive_factor);
                            if emissive_opt.is_some()
                                && mesh.emissive.is_none()
                                && mesh_emissive_factor == [0.0, 0.0, 0.0]
                            {
                                em_rgb = [1.0, 1.0, 1.0];
                            }
                            let em_strength = mesh
                                .emissive_strength
                                .unwrap_or(mesh_emissive_strength)
                                .max(0.0);
                            let emissive_factor = [
                                em_rgb[0] * em_strength,
                                em_rgb[1] * em_strength,
                                em_rgb[2] * em_strength,
                                normal_scale,
                            ];
                            let map_flags = [
                                if normal_opt.is_some() { 1.0 } else { 0.0 },
                                if mr_opt.is_some() { 1.0 } else { 0.0 },
                                if emissive_opt.is_some() { 1.0 } else { 0.0 },
                                if ao_opt.is_some() { 1.0 } else { 0.0 },
                            ];
                            let use_tex = if albedo_opt.is_some() { 1.0 } else { 0.0 };
                            let material_key = MaterialKey {
                                albedo: albedo_opt.unwrap_or_else(|| "__white".to_string()),
                                normal: normal_opt.unwrap_or_else(|| "__flat_normal".to_string()),
                                mr: mr_opt.unwrap_or_else(|| "__white_linear".to_string()),
                                emissive: emissive_opt.unwrap_or_else(|| "__black".to_string()),
                                ao: ao_opt.unwrap_or_else(|| "__white_linear".to_string()),
                                nearest: false,
                            };
                            let pid = ensure_pick_id();
                            let world_aabb =
                                local_aabb.map(|(mn, mx)| transform_aabb(model, mn, mx));
                            let in_camera_frustum = world_aabb
                                .is_none_or(|(mn, mx)| aabb_in_frustum(mn, mx, &cam_planes));
                            items.push(DrawItem {
                                uniform: DrawUniform {
                                    model: model.to_cols_array_2d(),
                                    normal_mat: normal_mat.to_cols_array_2d(),
                                    base_color,
                                    pbr_flags: [metallic, roughness, 0.0, use_tex],
                                    entity_id_pad: [
                                        pid,
                                        u32::from(mesh.receive_shadow),
                                        pad_z,
                                        pad_w,
                                    ],
                                    custom_params,
                                    emissive_factor,
                                    map_flags,
                                },
                                buffer: DrawBuffer::Static(mesh_key),
                                material_key,
                                custom_shader_key: custom_shader_key.clone(),
                                custom_shader_source: custom_shader_source.clone(),
                                is_alpha_2d: false,
                                is_unlit_2d: false,
                                is_lit_2d: false,
                                is_translucent_3d,
                                double_sided,
                                transmission,
                                cam_dist_sq,
                                cast_shadow: mesh.cast_shadow && !is_translucent_3d,
                                sort_key: (0, 0, eid.clone()),
                                world_aabb,
                                in_camera_frustum,
                            });
                        }
                    }
                    MeshAssetRef::Skinned(asset_key) => {
                        if let Some((
                            fallback_metallic,
                            fallback_roughness,
                            fallback_emissive_factor,
                            fallback_emissive_strength,
                        )) = self.update_skinned_mesh(eid, &asset_key, ent, model, world)
                        {
                            let skinned_world_aabb = self
                                .skinned_meshes
                                .get(eid)
                                .and_then(|sk| compute_local_aabb_from_verts(&sk.scratch_verts))
                                .map(|(mn, mx)| transform_aabb(model, mn, mx));
                            let skinned_in_frustum = skinned_world_aabb
                                .is_none_or(|(mn, mx)| aabb_in_frustum(mn, mx, &cam_planes));
                            let ext_albedo =
                                self.resolve_mesh_map(world, mesh.albedo_map.as_deref(), true);
                            let ext_normal =
                                self.resolve_mesh_map(world, mesh.normal_map.as_deref(), false);
                            let ext_mr = self.resolve_mesh_map(
                                world,
                                mesh.metallic_roughness_map.as_deref(),
                                false,
                            );
                            let ext_emissive =
                                self.resolve_mesh_map(world, mesh.emissive_map.as_deref(), true);
                            let ext_ao =
                                self.resolve_mesh_map(world, mesh.ao_map.as_deref(), false);
                            let submeshes: Vec<zulvox_anim::SkinnedSubMesh> = self
                                .skinned_assets
                                .get(&asset_key)
                                .map(|a| {
                                    if a.submeshes.is_empty() {
                                        vec![zulvox_anim::SkinnedSubMesh {
                                            first_index: 0,
                                            index_count: a.indices.len() as u32,
                                            base_color: a.base_color,
                                            metallic: fallback_metallic,
                                            roughness: fallback_roughness,
                                            normal_scale: 1.0,
                                            emissive_factor: fallback_emissive_factor,
                                            emissive_strength: fallback_emissive_strength,
                                            alpha_mode: 0,
                                            alpha_cutoff: 0.5,
                                            double_sided: false,
                                            transmission: 0.0,
                                            ior: 1.5,
                                            albedo_tex: None,
                                            normal_tex: None,
                                            mr_tex: None,
                                            emissive_tex: None,
                                            ao_tex: None,
                                        }]
                                    } else {
                                        a.submeshes.clone()
                                    }
                                })
                                .unwrap_or_default();
                            for sub in submeshes {
                                let albedo_opt = ext_albedo.clone().or_else(|| {
                                    sub.albedo_tex.and_then(|ti| {
                                        self.ensure_skinned_tex(&asset_key, ti, true)
                                    })
                                });
                                let normal_opt = ext_normal.clone().or_else(|| {
                                    sub.normal_tex.and_then(|ti| {
                                        self.ensure_skinned_tex(&asset_key, ti, false)
                                    })
                                });
                                let mr_opt = ext_mr.clone().or_else(|| {
                                    sub.mr_tex.and_then(|ti| {
                                        self.ensure_skinned_tex(&asset_key, ti, false)
                                    })
                                });
                                let emissive_opt = ext_emissive.clone().or_else(|| {
                                    sub.emissive_tex.and_then(|ti| {
                                        self.ensure_skinned_tex(&asset_key, ti, true)
                                    })
                                });
                                let ao_opt = ext_ao.clone().or_else(|| {
                                    sub.ao_tex.and_then(|ti| {
                                        self.ensure_skinned_tex(&asset_key, ti, false)
                                    })
                                });

                                let mut base_color = mesh
                                    .color
                                    .as_deref()
                                    .map(parse_hex_color_linear)
                                    .unwrap_or(sub.base_color);
                                base_color[3] *= opacity;
                                let transmission = mesh
                                    .transmission
                                    .unwrap_or(sub.transmission)
                                    .clamp(0.0, 1.0);
                                let ior = mesh.ior.unwrap_or(sub.ior).clamp(1.0, 3.0);
                                let double_sided = mesh.double_sided.unwrap_or(sub.double_sided);
                                let alpha_cutoff = mesh
                                    .alpha_cutoff
                                    .unwrap_or(sub.alpha_cutoff)
                                    .clamp(0.0, 1.0);
                                let mut alpha_mode = mesh_alpha_override.unwrap_or(sub.alpha_mode);
                                if alpha_mode == 0 && (base_color[3] < 0.999 || transmission > 0.01)
                                {
                                    alpha_mode = 2;
                                }
                                let is_translucent_3d = alpha_mode == 2 || transmission > 0.01;
                                let (pad_z, pad_w) = pack_material_pad(
                                    alpha_mode,
                                    alpha_cutoff,
                                    double_sided,
                                    transmission,
                                    ior,
                                );

                                let eff_metallic =
                                    mesh.metallic.unwrap_or(sub.metallic).clamp(0.0, 1.0);
                                let eff_roughness =
                                    mesh.roughness.unwrap_or(sub.roughness).clamp(0.05, 1.0);
                                let normal_scale = mesh.normal_scale.unwrap_or(sub.normal_scale);
                                let mut em_rgb = mesh
                                    .emissive
                                    .as_deref()
                                    .map(|h| {
                                        let c = parse_hex_color_linear(h);
                                        [c[0], c[1], c[2]]
                                    })
                                    .unwrap_or(sub.emissive_factor);
                                if emissive_opt.is_some()
                                    && mesh.emissive.is_none()
                                    && sub.emissive_factor == [0.0, 0.0, 0.0]
                                {
                                    em_rgb = [1.0, 1.0, 1.0];
                                }
                                let em_strength = mesh
                                    .emissive_strength
                                    .unwrap_or(sub.emissive_strength)
                                    .max(0.0);
                                let use_tex = if albedo_opt.is_some() { 1.0 } else { 0.0 };
                                let map_flags = [
                                    if normal_opt.is_some() { 1.0 } else { 0.0 },
                                    if mr_opt.is_some() { 1.0 } else { 0.0 },
                                    if emissive_opt.is_some() { 1.0 } else { 0.0 },
                                    if ao_opt.is_some() { 1.0 } else { 0.0 },
                                ];
                                let material_key = MaterialKey {
                                    albedo: albedo_opt.unwrap_or_else(|| "__white".to_string()),
                                    normal: normal_opt
                                        .unwrap_or_else(|| "__flat_normal".to_string()),
                                    mr: mr_opt.unwrap_or_else(|| "__white_linear".to_string()),
                                    emissive: emissive_opt.unwrap_or_else(|| "__black".to_string()),
                                    ao: ao_opt.unwrap_or_else(|| "__white_linear".to_string()),
                                    nearest: false,
                                };
                                let pid = ensure_pick_id();
                                items.push(DrawItem {
                                    uniform: DrawUniform {
                                        model: model.to_cols_array_2d(),
                                        normal_mat: normal_mat.to_cols_array_2d(),
                                        base_color,
                                        pbr_flags: [eff_metallic, eff_roughness, 0.0, use_tex],
                                        entity_id_pad: [
                                            pid,
                                            u32::from(mesh.receive_shadow),
                                            pad_z,
                                            pad_w,
                                        ],
                                        custom_params,
                                        emissive_factor: [
                                            em_rgb[0] * em_strength,
                                            em_rgb[1] * em_strength,
                                            em_rgb[2] * em_strength,
                                            normal_scale,
                                        ],
                                        map_flags,
                                    },
                                    buffer: DrawBuffer::Skinned {
                                        entity_id: eid.clone(),
                                        first_index: sub.first_index,
                                        index_count: sub.index_count,
                                    },
                                    material_key,
                                    custom_shader_key: custom_shader_key.clone(),
                                    custom_shader_source: custom_shader_source.clone(),
                                    is_alpha_2d: false,
                                    is_unlit_2d: false,
                                    is_lit_2d: false,
                                    is_translucent_3d,
                                    double_sided,
                                    transmission,
                                    cam_dist_sq,
                                    cast_shadow: mesh.cast_shadow && !is_translucent_3d,
                                    sort_key: (0, 0, eid.clone()),
                                    world_aabb: skinned_world_aabb,
                                    in_camera_frustum: skinned_in_frustum,
                                });
                            }
                        }
                    }
                }
            }

            if let Some(Component::Terrain(tc)) = ent.components.get("terrain") {
                let mut hasher = DefaultHasher::new();
                eid.hash(&mut hasher);
                if let Ok(serialized) = serde_json::to_string(tc) {
                    serialized.hash(&mut hasher);
                }
                let cached_grid = world.terrain_grids.get(eid);
                if let Some(g) = cached_grid {
                    g.width.hash(&mut hasher);
                    g.depth.hash(&mut hasher);
                    g.size[0].to_bits().hash(&mut hasher);
                    g.size[1].to_bits().hash(&mut hasher);
                    for h in &g.heights {
                        h.to_bits().hash(&mut hasher);
                    }
                }
                let mesh_key = format!("terrain:{eid}:{:016x}", hasher.finish());
                let cached_ok = if self.meshes.contains_key(&mesh_key) {
                    true
                } else {
                    let owned_grid;
                    let grid = if let Some(g) = cached_grid {
                        g
                    } else {
                        owned_grid = zulvox_terrain::evaluate_terrain(tc);
                        &owned_grid
                    };
                    let tmesh = zulvox_terrain::build_terrain_mesh(grid, tc);
                    if tmesh.positions.is_empty() || tmesh.indices.is_empty() {
                        false
                    } else {
                        let vertices: Vec<Vertex3D> = (0..tmesh.positions.len())
                            .map(|i| Vertex3D {
                                pos: tmesh.positions[i],
                                normal: tmesh.normals[i],
                                uv: tmesh.uvs[i],
                                color: tmesh.colors[i],
                            })
                            .collect();
                        let cpu = CpuMesh::simple(
                            vertices,
                            tmesh.indices,
                            [1.0, 1.0, 1.0, 1.0],
                            0.05,
                            0.85,
                        );
                        let gpu_m = self.upload_cpu_mesh(&mesh_key, &cpu, None);
                        self.meshes.insert(mesh_key.clone(), gpu_m);
                        true
                    }
                };
                if cached_ok {
                    let model = Mat4::from_scale_rotation_translation(scale, rot, pos);
                    let normal_mat = model.inverse().transpose();
                    let pid = ensure_pick_id();
                    let world_aabb = self
                        .meshes
                        .get(&mesh_key)
                        .and_then(|gm| gm.local_aabb)
                        .map(|(mn, mx)| transform_aabb(model, mn, mx));
                    let in_camera_frustum =
                        world_aabb.is_none_or(|(mn, mx)| aabb_in_frustum(mn, mx, &cam_planes));
                    items.push(DrawItem {
                        uniform: DrawUniform {
                            model: model.to_cols_array_2d(),
                            normal_mat: normal_mat.to_cols_array_2d(),
                            base_color: [1.0, 1.0, 1.0, 1.0],
                            pbr_flags: [0.05, 0.85, 0.0, 0.0],
                            entity_id_pad: [pid, 1, 0, 0],
                            custom_params: [[0.0; 4]; 4],
                            emissive_factor: [0.0, 0.0, 0.0, 1.0],
                            map_flags: [0.0; 4],
                        },
                        buffer: DrawBuffer::Static(mesh_key),
                        material_key: MaterialKey::albedo_only("__white".to_string(), false),
                        custom_shader_key: None,
                        custom_shader_source: None,
                        is_alpha_2d: false,
                        is_unlit_2d: false,
                        is_lit_2d: false,
                        is_translucent_3d: false,
                        double_sided: false,
                        transmission: 0.0,
                        cam_dist_sq: 0.0,
                        cast_shadow: false,
                        sort_key: (-5, 0, eid.clone()),
                        world_aabb,
                        in_camera_frustum,
                    });
                }
            }

            if let Some(Component::Foliage(fol)) = ent.components.get("foliage")
                && fol.enabled
                && fol.count > 0
            {
                let fkey = foliage_cache_key(fol, pos.to_array(), rot.to_array(), scale.to_array());
                let instances = match self.foliage_cache.get(eid) {
                    Some((k, list)) if *k == fkey => list.clone(),
                    _ => {
                        let generated = generate_foliage_instances(
                            fol,
                            world,
                            pos.to_array(),
                            rot.to_array(),
                            scale.to_array(),
                        );
                        self.foliage_cache
                            .insert(eid.clone(), (fkey, generated.clone()));
                        generated
                    }
                };
                if !instances.is_empty() {
                    if world.scene.meta.space == SceneSpace::ThreeD {
                        if let Some(MeshAssetRef::Static(mesh_key)) =
                            self.ensure_mesh_asset(world, &fol.asset)
                        {
                            let temp_mesh: MeshComponent =
                                serde_json::from_value(serde_json::json!({
                                    "asset": fol.asset,
                                    "material": fol.material,
                                    "color": fol.color,
                                    "castShadow": fol.cast_shadow,
                                    "receiveShadow": true
                                }))
                                .expect("foliage temp mesh");
                            let eff = self.resolve_effective_mesh_material(world, &temp_mesh);
                            let (
                                mbc,
                                m_met,
                                m_rough,
                                m_nscale,
                                m_em,
                                m_em_str,
                                m_ds,
                                emb_albedo,
                                emb_normal,
                                emb_mr,
                                emb_em,
                                emb_ao,
                                local_aabb,
                            ) = {
                                let gm = &self.meshes[&mesh_key];
                                (
                                    gm.base_color,
                                    gm.metallic,
                                    gm.roughness,
                                    gm.normal_scale,
                                    gm.emissive_factor,
                                    gm.emissive_strength,
                                    gm.double_sided,
                                    gm.texture_key.clone(),
                                    gm.normal_key.clone(),
                                    gm.mr_key.clone(),
                                    gm.emissive_key.clone(),
                                    gm.ao_key.clone(),
                                    gm.local_aabb,
                                )
                            };
                            let albedo_opt = self
                                .resolve_mesh_map(world, eff.albedo_map.as_deref(), true)
                                .or(emb_albedo);
                            let normal_opt = self
                                .resolve_mesh_map(world, eff.normal_map.as_deref(), false)
                                .or(emb_normal);
                            let mr_opt = self
                                .resolve_mesh_map(
                                    world,
                                    eff.metallic_roughness_map.as_deref(),
                                    false,
                                )
                                .or(emb_mr);
                            let em_opt = self
                                .resolve_mesh_map(world, eff.emissive_map.as_deref(), true)
                                .or(emb_em);
                            let ao_opt = self
                                .resolve_mesh_map(world, eff.ao_map.as_deref(), false)
                                .or(emb_ao);
                            let base_color = eff
                                .color
                                .as_deref()
                                .map(parse_hex_color_linear)
                                .unwrap_or(mbc);
                            let metallic = eff.metallic.unwrap_or(m_met).clamp(0.0, 1.0);
                            let roughness = eff.roughness.unwrap_or(m_rough).clamp(0.05, 1.0);
                            let normal_scale = eff.normal_scale.unwrap_or(m_nscale);
                            let em_rgb = eff
                                .emissive
                                .as_deref()
                                .map(|h| {
                                    let c = parse_hex_color_linear(h);
                                    [c[0], c[1], c[2]]
                                })
                                .unwrap_or(m_em);
                            let em_strength = eff.emissive_strength.unwrap_or(m_em_str).max(0.0);
                            let use_tex = if albedo_opt.is_some() { 1.0 } else { 0.0 };
                            let double_sided = eff.double_sided.unwrap_or(m_ds);
                            let (pad_z, pad_w) = pack_material_pad(0, 0.5, double_sided, 0.0, 1.5);
                            let mat_key = MaterialKey {
                                albedo: albedo_opt.unwrap_or_else(|| "__white".to_string()),
                                normal: normal_opt.unwrap_or_else(|| "__flat_normal".to_string()),
                                mr: mr_opt.unwrap_or_else(|| "__white_linear".to_string()),
                                emissive: em_opt.unwrap_or_else(|| "__black".to_string()),
                                ao: ao_opt.unwrap_or_else(|| "__white_linear".to_string()),
                                nearest: false,
                            };
                            let map_flags = [
                                if mat_key.normal != "__flat_normal" {
                                    1.0
                                } else {
                                    0.0
                                },
                                if mat_key.mr != "__white_linear" {
                                    1.0
                                } else {
                                    0.0
                                },
                                if mat_key.emissive != "__black" {
                                    1.0
                                } else {
                                    0.0
                                },
                                if mat_key.ao != "__white_linear" {
                                    1.0
                                } else {
                                    0.0
                                },
                            ];
                            // Emit contiguously so build_instanced_cull_plan collapses into 1 indirect draw call.
                            for (fi, inst) in instances.iter().enumerate() {
                                let model = inst.model_matrix();
                                let normal_mat = model.inverse().transpose();
                                let world_aabb =
                                    local_aabb.map(|(mn, mx)| transform_aabb(model, mn, mx));
                                let in_camera_frustum = world_aabb
                                    .is_none_or(|(mn, mx)| aabb_in_frustum(mn, mx, &cam_planes));
                                items.push(DrawItem {
                                    uniform: DrawUniform {
                                        model: model.to_cols_array_2d(),
                                        normal_mat: normal_mat.to_cols_array_2d(),
                                        base_color,
                                        pbr_flags: [metallic, roughness, 0.0, use_tex],
                                        entity_id_pad: [0, 1, pad_z, pad_w],
                                        custom_params: [[0.0; 4]; 4],
                                        emissive_factor: [
                                            em_rgb[0] * em_strength,
                                            em_rgb[1] * em_strength,
                                            em_rgb[2] * em_strength,
                                            normal_scale,
                                        ],
                                        map_flags,
                                    },
                                    buffer: DrawBuffer::Static(mesh_key.clone()),
                                    material_key: mat_key.clone(),
                                    custom_shader_key: None,
                                    custom_shader_source: None,
                                    is_alpha_2d: false,
                                    is_unlit_2d: false,
                                    is_lit_2d: false,
                                    is_translucent_3d: false,
                                    double_sided,
                                    transmission: 0.0,
                                    cam_dist_sq: 0.0,
                                    cast_shadow: fol.cast_shadow,
                                    sort_key: (0, 0, format!("{eid}#fol#{fi:04}")),
                                    world_aabb,
                                    in_camera_frustum,
                                });
                            }
                        }
                    } else {
                        let tex_opt = self.resolve_mesh_map(world, Some(&fol.asset), true);
                        let (tex_key, use_tex) = match tex_opt {
                            Some(tk) => (tk, 1.0),
                            None => ("__white".to_string(), 0.0),
                        };
                        let base_color = fol
                            .color
                            .as_deref()
                            .map(parse_hex_color_linear)
                            .unwrap_or([0.2, 0.78, 0.42, 1.0]);
                        let qkey = "builtin:quad".to_string();
                        if !self.meshes.contains_key(&qkey) {
                            let cpu = build_builtin_mesh("builtin:quad");
                            let gm = self.upload_cpu_mesh(&qkey, &cpu, None);
                            self.meshes.insert(qkey.clone(), gm);
                        }
                        let mat_key = MaterialKey::albedo_only(tex_key, true);
                        for (fi, inst) in instances.iter().enumerate() {
                            let model = inst.model_matrix_2d(pos.z + 0.02);
                            items.push(DrawItem {
                                uniform: DrawUniform {
                                    model: model.to_cols_array_2d(),
                                    normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                                    base_color,
                                    pbr_flags: [0.0, 1.0, 1.0, use_tex],
                                    entity_id_pad: [0, 0, 0, 0],
                                    custom_params: [[0.0; 4]; 4],
                                    emissive_factor: [0.0, 0.0, 0.0, 1.0],
                                    map_flags: [0.0; 4],
                                },
                                buffer: DrawBuffer::Static(qkey.clone()),
                                material_key: mat_key.clone(),
                                custom_shader_key: None,
                                custom_shader_source: None,
                                is_alpha_2d: true,
                                is_unlit_2d: true,
                                is_lit_2d: false,
                                is_translucent_3d: false,
                                double_sided: true,
                                transmission: 0.0,
                                cam_dist_sq: 0.0,
                                cast_shadow: false,
                                sort_key: (1, 10, format!("{eid}#fol#{fi:04}")),
                                world_aabb: None,
                                in_camera_frustum: true,
                            });
                        }
                    }
                }
            }

            if let Some(Component::Tilemap(tm)) = ent.components.get("tilemap") {
                if tm.occluders && occluders_2d.len() < MAX_OCCLUDERS_2D {
                    let mut occs = extract_tilemap_occluders(tm, pos, scale);
                    let rem = MAX_OCCLUDERS_2D.saturating_sub(occluders_2d.len());
                    occs.truncate(rem);
                    occluders_2d.extend(occs);
                }
                let tex_info = if let Some(decl) = world.scene.assets.get(&tm.tileset) {
                    let norm = normalize_asset_source(&decl.path);
                    self.known_asset_aliases
                        .entry(tm.tileset.clone())
                        .or_default()
                        .insert(norm);
                    self.load_image_texture(&decl.path, true)
                } else {
                    None
                };
                let normal_info = tm.normal_tileset.as_deref().and_then(|k| {
                    let decl = world.scene.assets.get(k)?;
                    let norm = normalize_asset_source(&decl.path);
                    self.known_asset_aliases
                        .entry(k.to_string())
                        .or_default()
                        .insert(norm);
                    self.load_image_texture(&decl.path, false)
                });
                let dims = tex_info.as_ref().map(|(_, w, h)| (*w, *h));
                let mut hasher = DefaultHasher::new();
                eid.hash(&mut hasher);
                dims.hash(&mut hasher);
                if let Ok(serialized) = serde_json::to_string(tm) {
                    serialized.hash(&mut hasher);
                }
                let mesh_key = format!("tilemap:{eid}:{:016x}", hasher.finish());
                let cached_ok = if self.meshes.contains_key(&mesh_key) {
                    true
                } else {
                    let cpu = build_tilemap_mesh(tm, dims);
                    if cpu.vertices.is_empty() {
                        false
                    } else {
                        let gpu_m = self.upload_cpu_mesh(&mesh_key, &cpu, None);
                        self.meshes.insert(mesh_key.clone(), gpu_m);
                        true
                    }
                };
                if cached_ok {
                    let (tex_key, use_tex) = match tex_info {
                        Some((tk, _, _)) => (tk, 1.0),
                        None => ("__white".to_string(), 0.0),
                    };
                    let (normal_key, has_normal) = match normal_info {
                        Some((nk, _, _)) => (nk, 1.0),
                        None => ("__flat_normal".to_string(), 0.0),
                    };
                    let is_lit_2d = tm.lit || has_normal > 0.5;
                    let model = Mat4::from_scale_rotation_translation(scale, rot, pos);
                    let pid = ensure_pick_id();
                    let world_aabb = self
                        .meshes
                        .get(&mesh_key)
                        .and_then(|gm| gm.local_aabb)
                        .map(|(mn, mx)| transform_aabb(model, mn, mx));
                    let in_camera_frustum =
                        world_aabb.is_none_or(|(mn, mx)| aabb_in_frustum(mn, mx, &cam_planes));
                    items.push(DrawItem {
                        uniform: DrawUniform {
                            model: model.to_cols_array_2d(),
                            normal_mat: Mat4::from_quat(rot).to_cols_array_2d(),
                            base_color: [1.0, 1.0, 1.0, 1.0],
                            pbr_flags: [0.0, 1.0, 1.0, use_tex],
                            entity_id_pad: [pid, 0, 0, 0],
                            custom_params: [[0.0; 4]; 4],
                            emissive_factor: [0.0, 0.0, 0.0, 1.0],
                            map_flags: [has_normal, 0.0, 0.0, 0.0],
                        },
                        buffer: DrawBuffer::Static(mesh_key),
                        material_key: MaterialKey {
                            albedo: tex_key,
                            normal: normal_key,
                            mr: "__white_linear".to_string(),
                            emissive: "__black".to_string(),
                            ao: "__white_linear".to_string(),
                            nearest: true,
                        },
                        custom_shader_key: None,
                        custom_shader_source: None,
                        is_alpha_2d: false,
                        is_unlit_2d: !is_lit_2d,
                        is_lit_2d,
                        is_translucent_3d: false,
                        double_sided: true,
                        transmission: 0.0,
                        cam_dist_sq: 0.0,
                        cast_shadow: false,
                        sort_key: (-10, 0, eid.clone()),
                        world_aabb,
                        in_camera_frustum,
                    });
                }
            }

            if let Some(Component::Sprite(sp)) = ent.components.get("sprite") {
                let ov = world.sprite_overrides.get(eid);
                let eff_sprite_visible = ov.and_then(|o| o.visible).unwrap_or(sp.visible);
                if eff_sprite_visible {
                    let eff_asset_override =
                        ov.and_then(|o| o.asset.as_ref()).map(|opt| opt.as_deref());
                    let eff_asset = eff_asset_override.unwrap_or(sp.asset.as_deref());
                    let ov_sheet_key = ov.and_then(|o| o.sheet.as_deref());
                    let anim_sheet_doc = ov_sheet_key
                        .and_then(|sk| {
                            world
                                .spritesheets
                                .get(sk)
                                .map(|doc| (ent.sprite_anim_state.as_ref(), doc))
                        })
                        .or_else(|| {
                            ent.sprite_anim_state.as_ref().and_then(|sa| {
                                world
                                    .spritesheets
                                    .get(&sa.sheet_id)
                                    .map(|doc| (Some(sa), doc))
                            })
                        });
                    let (tex_path_opt, uv_rect, sa_flip_x) = if let Some((sa_opt, sheet_doc)) =
                        anim_sheet_doc
                    {
                        let resolved = if let Some(explicit_asset) = eff_asset_override.flatten() {
                            if let Some(d) = world.scene.assets.get(explicit_asset) {
                                self.known_asset_aliases
                                    .entry(explicit_asset.to_string())
                                    .or_default()
                                    .insert(normalize_asset_source(&d.path));
                                Some(d.path.as_str())
                            } else {
                                Self::is_safe_relative_path(explicit_asset)
                                    .then_some(explicit_asset)
                            }
                        } else if let Some(d) = world.scene.assets.get(&sheet_doc.texture) {
                            self.known_asset_aliases
                                .entry(sheet_doc.texture.clone())
                                .or_default()
                                .insert(normalize_asset_source(&d.path));
                            Some(d.path.as_str())
                        } else {
                            Some(sheet_doc.texture.as_str())
                        };
                        let uv_rect = if let Some(sa) = sa_opt {
                            if ov_sheet_key.is_none() || ov_sheet_key == Some(sa.sheet_id.as_str())
                            {
                                sa.uv_rect
                            } else {
                                let cols = sheet_doc.columns.max(1);
                                let rows = sheet_doc.rows.max(1);
                                [0.0, 0.0, 1.0 / cols as f32, 1.0 / rows as f32]
                            }
                        } else {
                            let cols = sheet_doc.columns.max(1);
                            let rows = sheet_doc.rows.max(1);
                            [0.0, 0.0, 1.0 / cols as f32, 1.0 / rows as f32]
                        };
                        (resolved, uv_rect, sa_opt.and_then(|sa| sa.flip_x_override))
                    } else {
                        let p = eff_asset.and_then(|key| {
                            if let Some(decl) = world.scene.assets.get(key) {
                                self.known_asset_aliases
                                    .entry(key.to_string())
                                    .or_default()
                                    .insert(normalize_asset_source(&decl.path));
                                Some(decl.path.as_str())
                            } else {
                                Self::is_safe_relative_path(key).then_some(key)
                            }
                        });
                        (
                            p,
                            [0.0, 0.0, 1.0, 1.0],
                            ent.sprite_anim_state
                                .as_ref()
                                .and_then(|sa| sa.flip_x_override),
                        )
                    };
                    let tex_info = tex_path_opt.and_then(|p| self.load_image_texture(p, true));
                    let normal_info = sp.normal_map.as_deref().and_then(|key| {
                        let decl = world.scene.assets.get(key)?;
                        self.known_asset_aliases
                            .entry(key.to_string())
                            .or_default()
                            .insert(normalize_asset_source(&decl.path));
                        self.load_image_texture(&decl.path, false)
                    });
                    let eff_palette_lut = ov
                        .and_then(|o| o.palette_lut.as_ref())
                        .map(|opt| opt.as_deref())
                        .unwrap_or(sp.palette_lut.as_deref());
                    let lut_info = eff_palette_lut.and_then(|key| {
                        let p = if let Some(decl) = world.scene.assets.get(key) {
                            self.known_asset_aliases
                                .entry(key.to_string())
                                .or_default()
                                .insert(normalize_asset_source(&decl.path));
                            decl.path.as_str()
                        } else if Self::is_safe_relative_path(key) {
                            key
                        } else {
                            return None;
                        };
                        self.load_image_texture(p, true)
                    });
                    let (tex_key, use_tex) = match tex_info {
                        Some((tk, _, _)) => (tk, 1.0),
                        None => ("__white".to_string(), 0.0),
                    };
                    let (normal_key, has_normal) = match normal_info {
                        Some((nk, _, _)) => (nk, 1.0),
                        None => ("__flat_normal".to_string(), 0.0),
                    };
                    let (emissive_key, has_palette_lut, lut_width) = match lut_info {
                        Some((lk, lw, _)) => (lk, 1.0, lw.max(1) as f32),
                        None => ("__black".to_string(), 0.0, 1.0),
                    };
                    let is_lit_2d = sp.lit || has_normal > 0.5;
                    let eff_flip_x = ov.and_then(|o| o.flip_x).or(sa_flip_x).unwrap_or(sp.flip_x);
                    let eff_flip_y = ov.and_then(|o| o.flip_y).unwrap_or(sp.flip_y);
                    let mesh_key = if anim_sheet_doc.is_some() || uv_rect != [0.0, 0.0, 1.0, 1.0] {
                        format!(
                            "sprite:{:08x}:{:08x}:{:08x}:{:08x}:{}:{}:{:08x}:{:08x}:{:08x}:{:08x}",
                            sp.size[0].to_bits(),
                            sp.size[1].to_bits(),
                            sp.anchor[0].to_bits(),
                            sp.anchor[1].to_bits(),
                            eff_flip_x as u8,
                            eff_flip_y as u8,
                            uv_rect[0].to_bits(),
                            uv_rect[1].to_bits(),
                            uv_rect[2].to_bits(),
                            uv_rect[3].to_bits(),
                        )
                    } else {
                        format!(
                            "sprite:{:08x}:{:08x}:{:08x}:{:08x}:{}:{}",
                            sp.size[0].to_bits(),
                            sp.size[1].to_bits(),
                            sp.anchor[0].to_bits(),
                            sp.anchor[1].to_bits(),
                            eff_flip_x as u8,
                            eff_flip_y as u8
                        )
                    };
                    if !self.meshes.contains_key(&mesh_key) {
                        let mut eff_sp = sp.clone();
                        eff_sp.flip_x = eff_flip_x;
                        eff_sp.flip_y = eff_flip_y;
                        let cpu = build_sprite_quad_uv(&eff_sp, uv_rect, Some(eff_flip_x));
                        let gpu_m = self.upload_cpu_mesh(&mesh_key, &cpu, None);
                        self.meshes.insert(mesh_key.clone(), gpu_m);
                    }
                    let eff_color = ov
                        .and_then(|o| o.color.as_ref())
                        .map(|opt| opt.as_deref())
                        .unwrap_or(sp.color.as_deref());
                    let eff_opacity = ov
                        .and_then(|o| o.opacity)
                        .unwrap_or(sp.opacity)
                        .clamp(0.0, 1.0);
                    let mut base_color = eff_color
                        .map(parse_hex_color_linear)
                        .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                    base_color[3] *= eff_opacity;
                    let mut sp_pos = pos;
                    sp_pos.z += (sp.sort_layer as f32) * 0.01 + (sp.order as f32) * 0.001;
                    if sp.occluder && occluders_2d.len() < MAX_OCCLUDERS_2D {
                        let w = (sp.size[0] * scale.x).abs();
                        let h = (sp.size[1] * scale.y).abs();
                        let min_x = sp_pos.x - w * sp.anchor[0];
                        let min_y = sp_pos.y - h * sp.anchor[1];
                        occluders_2d.push(GpuOccluder2d {
                            bounds: [min_x, min_y, min_x + w, min_y + h],
                        });
                    }
                    let mut draw_positions = Vec::new();
                    if let Some(Component::Parallax2d(px)) = ent.components.get("parallax2d") {
                        let off = Vec2::from(px.offset.unwrap_or([0.0, 0.0]));
                        let auto = Vec2::from(px.autoscroll.unwrap_or([0.0, 0.0]));
                        let sc = Vec2::from(px.scroll_scale);
                        let shifted = if let Some(anchor) = px.screen_anchor
                            && px.scroll_scale == [0.0, 0.0]
                            && cam.basis.projection == "orthographic"
                        {
                            let logical_h = (viewport_h.max(1) as f32 / ui_scale.max(0.5)).max(1.0);
                            let world_per_px = (2.0 * ortho_half_h) / logical_h;
                            let anchor_world = cam_xy
                                + Vec2::new(
                                    (anchor[0] - 0.5) * 2.0 * ortho_half_w,
                                    (anchor[1] - 0.5) * 2.0 * ortho_half_h,
                                );
                            let screen_off = Vec2::from(px.screen_offset_px.unwrap_or([0.0, 0.0]))
                                * world_per_px;
                            anchor_world
                                + screen_off
                                + off
                                + auto * sim_time
                                + Vec2::new(sp_pos.x, sp_pos.y)
                        } else {
                            Vec2::new(sp_pos.x, sp_pos.y)
                                + off
                                + cam_xy * (Vec2::ONE - sc)
                                + auto * sim_time
                        };
                        let rep = px.repeat_size.unwrap_or([0.0, 0.0]);
                        let xs: Vec<f32> = if rep[0] > 1e-3 {
                            let rx = rep[0];
                            let wrapped = (shifted.x - cam_xy.x).rem_euclid(rx) + cam_xy.x;
                            let n = ((ortho_half_w / rx).ceil() as i32 + 1).clamp(1, 7);
                            (-n..=n).map(|k| wrapped + (k as f32) * rx).collect()
                        } else {
                            vec![shifted.x]
                        };
                        let ys: Vec<f32> = if rep[1] > 1e-3 {
                            let ry = rep[1];
                            let wrapped = (shifted.y - cam_xy.y).rem_euclid(ry) + cam_xy.y;
                            let n = ((ortho_half_h / ry).ceil() as i32 + 1).clamp(1, 7);
                            (-n..=n).map(|k| wrapped + (k as f32) * ry).collect()
                        } else {
                            vec![shifted.y]
                        };
                        for y in ys {
                            for &x in &xs {
                                let mut p = Vec3::new(x, y, sp_pos.z);
                                if let Some(step) = snap_step {
                                    p.x = (p.x / step).round() * step;
                                    p.y = (p.y / step).round() * step;
                                }
                                draw_positions.push(p);
                            }
                        }
                    } else {
                        draw_positions.push(sp_pos);
                    }
                    let pid = ensure_pick_id();
                    let mat_key = MaterialKey {
                        albedo: tex_key,
                        normal: normal_key,
                        mr: "__white_linear".to_string(),
                        emissive: emissive_key,
                        ao: "__white_linear".to_string(),
                        nearest: true,
                    };
                    let normal_mat = Mat4::from_quat(rot).to_cols_array_2d();
                    let map_flags = [
                        has_normal,
                        if eff_flip_x { 1.0 } else { 0.0 },
                        if eff_flip_y { 1.0 } else { 0.0 },
                        has_palette_lut,
                    ];
                    let (custom_shader_key, custom_shader_source) =
                        self.resolve_shader_cache_ref(world, sp.shader.as_deref());
                    let mut custom_params = if custom_shader_key.is_some() {
                        pack_shader_params(&sp.shader_params)
                    } else {
                        [[0.0; 4]; 4]
                    };
                    if has_palette_lut > 0.5 {
                        custom_params[3][0] = lut_width;
                    }
                    let local_aabb = self.meshes.get(&mesh_key).and_then(|gm| gm.local_aabb);
                    for dp in draw_positions {
                        let model = Mat4::from_scale_rotation_translation(scale, rot, dp);
                        let world_aabb = local_aabb.map(|(mn, mx)| transform_aabb(model, mn, mx));
                        let in_camera_frustum =
                            world_aabb.is_none_or(|(mn, mx)| aabb_in_frustum(mn, mx, &cam_planes));
                        items.push(DrawItem {
                            uniform: DrawUniform {
                                model: model.to_cols_array_2d(),
                                normal_mat,
                                base_color,
                                pbr_flags: [0.0, 1.0, 1.0, use_tex],
                                entity_id_pad: [pid, 0, 0, 0],
                                custom_params,
                                emissive_factor: [0.0, 0.0, 0.0, 1.0],
                                map_flags,
                            },
                            buffer: DrawBuffer::Static(mesh_key.clone()),
                            material_key: mat_key.clone(),
                            custom_shader_key: custom_shader_key.clone(),
                            custom_shader_source: custom_shader_source.clone(),
                            is_alpha_2d: true,
                            is_unlit_2d: !is_lit_2d,
                            is_lit_2d,
                            is_translucent_3d: false,
                            double_sided: true,
                            transmission: 0.0,
                            cam_dist_sq: 0.0,
                            cast_shadow: false,
                            sort_key: (sp.sort_layer, sp.order, eid.clone()),
                            world_aabb,
                            in_camera_frustum,
                        });
                    }
                }
            }
        }

        let ambient_2d = if lights_2d.is_empty() {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            let env = world.scene.meta.environment.as_ref();
            let col = env
                .and_then(|e| e.ambient_color.as_deref())
                .map(parse_hex_color_linear)
                .unwrap_or([0.22, 0.26, 0.32, 1.0]);
            let inten = env.and_then(|e| e.ambient_intensity).unwrap_or(0.65);
            [col[0], col[1], col[2], inten]
        };
        self.light2d
            .upload(&self.queue, ambient_2d, &lights_2d, &occluders_2d);

        let is_3d_space = world.scene.meta.space == SceneSpace::ThreeD;
        if self.upload_vfx_billboards(
            world,
            Vec3::from_array(cam.basis.eye),
            cam.forward,
            is_3d_space,
        ) {
            items.push(DrawItem {
                uniform: DrawUniform {
                    model: Mat4::IDENTITY.to_cols_array_2d(),
                    normal_mat: Mat4::IDENTITY.to_cols_array_2d(),
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    pbr_flags: [0.0, 1.0, 1.0, 0.0],
                    entity_id_pad: [0, 0, 0, 0],
                    custom_params: [[0.0; 4]; 4],
                    emissive_factor: [0.0, 0.0, 0.0, 1.0],
                    map_flags: [0.0; 4],
                },
                buffer: DrawBuffer::Vfx,
                material_key: MaterialKey::albedo_only("__white".to_string(), false),
                custom_shader_key: None,
                custom_shader_source: None,
                is_alpha_2d: true,
                is_unlit_2d: true,
                is_lit_2d: false,
                is_translucent_3d: false,
                double_sided: true,
                transmission: 0.0,
                cam_dist_sq: 0.0,
                cast_shadow: false,
                sort_key: (i32::MAX, 0, "__vfx_particles".to_string()),
                world_aabb: None,
                in_camera_frustum: true,
            });
        }

        // Preload declared decal textures so `collect_decal_draws` can borrow immutably.
        if world.scene.meta.space == SceneSpace::ThreeD {
            for ent in world.entities.values() {
                if !ent.alive || !ent.visible {
                    continue;
                }
                if let Some(Component::Decal(d)) = ent.components.get("decal")
                    && let Some(ref tex) = d.texture
                {
                    let _ = self.resolve_mesh_map(world, Some(tex), true);
                }
            }
        }

        // Opaque 3D/tilemaps first (0), then back-to-front translucent 3D (1), then 2D sprites/VFX (2).
        // Within bucket 0, group identical static 3D `(shader, double_sided, material, mesh)` runs
        // contiguously so GPU-driven indirect instancing collapses duplicate draws automatically.
        items.sort_by(|a, b| {
            let bucket = |i: &DrawItem| -> u8 {
                if i.is_alpha_2d {
                    2
                } else if i.is_translucent_3d {
                    1
                } else {
                    0
                }
            };
            let ba = bucket(a);
            let bb = bucket(b);
            ba.cmp(&bb).then_with(|| {
                if ba == 1 {
                    b.cam_dist_sq
                        .partial_cmp(&a.cam_dist_sq)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.sort_key.cmp(&b.sort_key))
                } else if ba == 0 {
                    fn static_key(i: &DrawItem) -> (u8, &str) {
                        match &i.buffer {
                            DrawBuffer::Static(mk) if !i.is_unlit_2d && !i.is_lit_2d => {
                                (0u8, mk.as_str())
                            }
                            _ => (1u8, ""),
                        }
                    }
                    let ka = static_key(a);
                    let kb = static_key(b);
                    ka.0.cmp(&kb.0)
                        .then_with(|| a.custom_shader_key.cmp(&b.custom_shader_key))
                        .then_with(|| a.double_sided.cmp(&b.double_sided))
                        .then_with(|| a.material_key.albedo.cmp(&b.material_key.albedo))
                        .then_with(|| a.material_key.normal.cmp(&b.material_key.normal))
                        .then_with(|| a.material_key.mr.cmp(&b.material_key.mr))
                        .then_with(|| a.material_key.emissive.cmp(&b.material_key.emissive))
                        .then_with(|| a.material_key.ao.cmp(&b.material_key.ao))
                        .then_with(|| a.material_key.nearest.cmp(&b.material_key.nearest))
                        .then_with(|| ka.1.cmp(kb.1))
                        .then_with(|| a.sort_key.cmp(&b.sort_key))
                } else {
                    a.sort_key.cmp(&b.sort_key)
                }
            })
        });
        for item in &items {
            self.ensure_material_bg(&item.material_key);
        }
        (items, id_to_entity)
    }

    fn clear_color(world: &World) -> wgpu::Color {
        let rgba = world
            .scene
            .meta
            .environment
            .as_ref()
            .and_then(|e| e.sky_color.as_deref())
            .map(parse_hex_color_linear)
            .unwrap_or([0.04, 0.06, 0.11, 1.0]);
        wgpu::Color {
            r: rgba[0] as f64,
            g: rgba[1] as f64,
            b: rgba[2] as f64,
            a: 1.0,
        }
    }

    fn ensure_virtual_meshes(&mut self, items: &[DrawItem], cluster_size: u32) {
        let clamped = cluster_size.clamp(16, 256);
        for item in items {
            if item.is_alpha_2d
                || item.is_unlit_2d
                || item.is_lit_2d
                || item.is_translucent_3d
                || item.custom_shader_key.is_some()
            {
                continue;
            }
            let DrawBuffer::Static(ref mesh_key) = item.buffer else {
                continue;
            };
            let needs_build = self.meshes.get(mesh_key).is_some_and(|gm| {
                gm.virtual_mesh
                    .as_ref()
                    .is_none_or(|vm| vm.mesh.cluster_size != clamped)
            });
            if !needs_build {
                continue;
            }
            let cpu = {
                let gm = &self.meshes[mesh_key];
                let verts: Vec<Vertex3D> = (0..gm.cpu_positions.len())
                    .map(|i| Vertex3D {
                        pos: gm.cpu_positions[i],
                        normal: gm.cpu_normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                        uv: [0.0, 0.0],
                        color: gm.cpu_colors.get(i).copied().unwrap_or([1.0; 4]),
                    })
                    .collect();
                CpuMesh::simple(verts, gm.cpu_indices.clone(), gm.base_color, 0.0, 0.5)
            };
            let vmesh = build_virtual_mesh(&cpu, clamped);
            if vmesh.packed_indices.is_empty() {
                continue;
            }
            let ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("zulvox-vg-packed-ib"),
                    contents: bytemuck::cast_slice(&vmesh.packed_indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
            if let Some(gm) = self.meshes.get_mut(mesh_key) {
                gm.virtual_mesh = Some(VirtualMeshGpu { mesh: vmesh, ib });
            }
        }
    }

    fn build_cluster_selections(
        &mut self,
        items: &[DrawItem],
        setup: &FrameSetup,
        viewport_h: u32,
    ) -> Option<Vec<Option<Vec<ClusterRange>>>> {
        let Some(ref vg_cfg) = setup.vg_cfg else {
            self.last_virtual_geo_stats = VirtualGeoStats::default();
            return None;
        };
        self.ensure_virtual_meshes(items, vg_cfg.cluster_size);
        let planes = extract_frustum_planes(setup.view_proj);
        let cam_pos = Vec3::from_array(setup.camera_pos);
        let vh = viewport_h.max(1) as f32;
        let mut total_stats = VirtualGeoStats::default();
        let mut selections = Vec::with_capacity(items.len());

        for item in items {
            if item.is_alpha_2d
                || item.is_unlit_2d
                || item.is_lit_2d
                || item.custom_shader_key.is_some()
                || item.sort_key.2.contains("#fol#")
            {
                selections.push(None);
                continue;
            }
            let DrawBuffer::Static(ref mesh_key) = item.buffer else {
                selections.push(None);
                continue;
            };
            let Some(vg) = self
                .meshes
                .get(mesh_key)
                .and_then(|gm| gm.virtual_mesh.as_ref())
            else {
                selections.push(None);
                continue;
            };
            if !item.in_camera_frustum {
                let n = vg.mesh.clusters.len() as u32;
                total_stats.total_clusters += n;
                total_stats.culled_clusters += n;
                selections.push(None);
                continue;
            }
            let model = Mat4::from_cols_array_2d(&item.uniform.model);
            let (ranges, stats) = select_visible_clusters(
                &vg.mesh,
                model,
                &planes,
                cam_pos,
                vh,
                setup.fov_rad,
                vg_cfg,
            );
            total_stats.accumulate(&stats);
            let all_lod0 = stats.visible_clusters == stats.total_clusters
                && stats.lod1_clusters == 0
                && stats.lod2_clusters == 0;
            if all_lod0 {
                // Fast path: draw the full original index buffer in a single call.
                selections.push(None);
            } else {
                selections.push(Some(coalesce_cluster_ranges(&ranges)));
            }
        }
        self.last_virtual_geo_stats = total_stats;
        Some(selections)
    }

    fn prepare_hd_resources(
        &mut self,
        setup: &FrameSetup,
        items: &[DrawItem],
        width: u32,
        height: u32,
    ) {
        if let Some(ref gi_cfg) = setup.gi_cfg {
            struct SkinnedVoxelScratch {
                eid: String,
                positions: Vec<[f32; 3]>,
                normals: Vec<[f32; 3]>,
                colors: Vec<[f32; 4]>,
                model: Mat4,
                normal_mat: Mat4,
                base_color: [f32; 4],
                emissive: [f32; 3],
                metallic: f32,
            }
            let mut skinned_tmp: Vec<SkinnedVoxelScratch> = Vec::new();
            for item in items {
                if item.is_alpha_2d || item.is_unlit_2d || item.is_lit_2d {
                    continue;
                }
                if let DrawBuffer::Skinned { entity_id: eid, .. } = &item.buffer
                    && let Some(sk) = self.skinned_meshes.get(eid)
                {
                    let mut bc = item.uniform.base_color;
                    if !item.material_key.albedo.starts_with("__")
                        && let Some(t) = self.textures.get(&item.material_key.albedo)
                    {
                        bc[0] *= t.mean_linear_rgb[0];
                        bc[1] *= t.mean_linear_rgb[1];
                        bc[2] *= t.mean_linear_rgb[2];
                    }
                    let mut em = [
                        item.uniform.emissive_factor[0],
                        item.uniform.emissive_factor[1],
                        item.uniform.emissive_factor[2],
                    ];
                    if !item.material_key.emissive.starts_with("__")
                        && let Some(t) = self.textures.get(&item.material_key.emissive)
                    {
                        em[0] *= t.mean_linear_rgb[0];
                        em[1] *= t.mean_linear_rgb[1];
                        em[2] *= t.mean_linear_rgb[2];
                    }
                    skinned_tmp.push(SkinnedVoxelScratch {
                        eid: eid.clone(),
                        positions: sk.scratch_verts.iter().map(|v| v.pos).collect(),
                        normals: sk.scratch_verts.iter().map(|v| v.normal).collect(),
                        colors: sk.scratch_verts.iter().map(|v| v.color).collect(),
                        model: Mat4::from_cols_array_2d(&item.uniform.model),
                        normal_mat: Mat4::from_cols_array_2d(&item.uniform.normal_mat),
                        base_color: bc,
                        emissive: em,
                        metallic: item.uniform.pbr_flags[0],
                    });
                }
            }
            let mut voxel_inputs: Vec<VoxelMeshInput<'_>> = Vec::new();
            for item in items {
                if item.is_alpha_2d || item.is_unlit_2d || item.is_lit_2d {
                    continue;
                }
                if let DrawBuffer::Static(mesh_key) = &item.buffer
                    && let Some(gm) = self.meshes.get(mesh_key)
                {
                    let mut bc = item.uniform.base_color;
                    if !item.material_key.albedo.starts_with("__")
                        && let Some(t) = self.textures.get(&item.material_key.albedo)
                    {
                        bc[0] *= t.mean_linear_rgb[0];
                        bc[1] *= t.mean_linear_rgb[1];
                        bc[2] *= t.mean_linear_rgb[2];
                    }
                    let mut em = [
                        item.uniform.emissive_factor[0],
                        item.uniform.emissive_factor[1],
                        item.uniform.emissive_factor[2],
                    ];
                    if !item.material_key.emissive.starts_with("__")
                        && let Some(t) = self.textures.get(&item.material_key.emissive)
                    {
                        em[0] *= t.mean_linear_rgb[0];
                        em[1] *= t.mean_linear_rgb[1];
                        em[2] *= t.mean_linear_rgb[2];
                    }
                    voxel_inputs.push(VoxelMeshInput {
                        positions: &gm.cpu_positions,
                        normals: &gm.cpu_normals,
                        colors: &gm.cpu_colors,
                        indices: &gm.cpu_indices,
                        model: Mat4::from_cols_array_2d(&item.uniform.model),
                        normal_mat: Mat4::from_cols_array_2d(&item.uniform.normal_mat),
                        base_color: bc,
                        emissive: em,
                        metallic: item.uniform.pbr_flags[0],
                    });
                }
            }
            for sv in &skinned_tmp {
                if let Some(sk) = self.skinned_meshes.get(&sv.eid) {
                    voxel_inputs.push(VoxelMeshInput {
                        positions: &sv.positions,
                        normals: &sv.normals,
                        colors: &sv.colors,
                        indices: &sk.indices,
                        model: sv.model,
                        normal_mat: sv.normal_mat,
                        base_color: sv.base_color,
                        emissive: sv.emissive,
                        metallic: sv.metallic,
                    });
                }
            }
            self.rtgi.update_voxel_field(
                &self.device,
                &self.queue,
                gi_cfg,
                &voxel_inputs,
                &setup.all_lights,
            );
            let pfx_t = self.postfx.targets();
            self.rtgi.ensure_targets(
                &self.device,
                width,
                height,
                &pfx_t.g_normal_rough_view,
                &pfx_t.hdr_depth_view,
                pfx_t.generation,
            );
        }

        if let Some(ref clouds_cfg) = setup.clouds_cfg {
            self.clouds.upload_uniforms(
                &self.queue,
                clouds_cfg,
                setup.view_proj,
                setup.camera_pos,
                setup.sun_dir_to_sun,
                setup.time_s,
                setup.fog_color_density,
                setup.shadow_uniforms.ibl_params[0],
            );
        }

        if let Some(ref ocean_cfg) = setup.ocean_cfg {
            self.ocean.ensure_grid(&self.device, ocean_cfg.extent);
            self.ocean.ensure_copies(&self.device, width, height);
            self.ocean.upload_uniforms(
                &self.queue,
                ocean_cfg,
                setup.view_proj,
                setup.camera_pos,
                setup.camera_fwd,
                setup.sun_dir_to_sun,
                setup.sun_color_intensity,
                setup.time_s,
                setup.fog_color_density,
                width,
                height,
            );
        }

        if setup.deferred_active {
            self.deferred.ensure_targets(&self.device, width, height);
            self.deferred.upload(
                &self.queue,
                setup.view_proj,
                setup.camera_pos,
                setup.camera_fwd,
                setup.uniforms.ambient,
                setup.fog_color_density,
                &setup.all_lights,
                setup.shadow_light_idx,
                width,
                height,
                setup.gi_cfg.is_some(),
                setup.gi_cfg.as_ref().map_or(0.0, |c| c.intensity),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gbuffer_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        g_normal_rough_view: &wgpu::TextureView,
        hdr_depth_view: &wgpu::TextureView,
        items: &[DrawItem],
        cluster_selections: Option<&[Option<Vec<ClusterRange>>]>,
        cull_plan: Option<&InstancedCullPlan>,
        cluster_indirect: Option<&[Option<(usize, usize)>]>,
        batch_stats: &mut RenderBatchStats,
    ) {
        let gbuf = self.deferred.targets();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-gbuffer-pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &gbuf.albedo_metal_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: g_normal_rough_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: -1.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &gbuf.emissive_ao_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: hdr_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.deferred.gbuffer_pipeline);
        pass.set_bind_group(0, &self.frame_bg, &[]);
        pass.set_bind_group(1, &self.draws_bg, &[]);
        let mut g1_is_culled = false;
        for (idx, item) in items.iter().enumerate() {
            if item.is_alpha_2d
                || item.is_unlit_2d
                || item.is_lit_2d
                || item.is_translucent_3d
                || item.custom_shader_key.is_some()
            {
                continue;
            }
            if let Some(plan) = cull_plan
                && let Some(bid) = plan.batch_of_item[idx]
            {
                let b = &plan.batches[bid];
                if idx != b.start_idx {
                    continue;
                }
                let mat_bg = &self.material_bgs[&item.material_key];
                pass.set_bind_group(2, mat_bg, &[]);
                let gpu_m = &self.meshes[&b.mesh_key];
                pass.set_vertex_buffer(0, gpu_m.vb.slice(..));
                pass.set_index_buffer(gpu_m.ib.slice(..), wgpu::IndexFormat::Uint32);
                if self.indirect_first_instance || b.base_instance == 0 {
                    if !g1_is_culled {
                        pass.set_bind_group(1, &self.gpu_cull.culled_draws_bg, &[]);
                        g1_is_culled = true;
                    }
                    pass.draw_indexed_indirect(
                        &self.gpu_cull.indirect_buf,
                        (bid as u64) * INDIRECT_ARGS_STRIDE,
                    );
                    batch_stats.indirect_batches += 1;
                } else {
                    if g1_is_culled {
                        pass.set_bind_group(1, &self.draws_bg, &[]);
                        g1_is_culled = false;
                    }
                    pass.draw_indexed(
                        0..b.index_count,
                        0,
                        b.start_idx as u32..(b.start_idx as u32 + b.count),
                    );
                }
                batch_stats.draw_calls += 1;
                batch_stats.instanced_batches += 1;
                continue;
            }
            if !item.in_camera_frustum {
                continue;
            }
            if g1_is_culled {
                pass.set_bind_group(1, &self.draws_bg, &[]);
                g1_is_culled = false;
            }
            let mat_bg = &self.material_bgs[&item.material_key];
            pass.set_bind_group(2, mat_bg, &[]);
            match &item.buffer {
                DrawBuffer::Static(mesh_key) => {
                    let gpu_m = &self.meshes[mesh_key];
                    pass.set_vertex_buffer(0, gpu_m.vb.slice(..));
                    if let Some((slot_start, slot_count)) = cluster_indirect
                        .and_then(|s| s.get(idx))
                        .and_then(Option::as_ref)
                        .copied()
                        && let Some(vg) = gpu_m.virtual_mesh.as_ref()
                        && (self.indirect_first_instance || idx == 0)
                    {
                        pass.set_index_buffer(vg.ib.slice(..), wgpu::IndexFormat::Uint32);
                        for s in 0..slot_count {
                            pass.draw_indexed_indirect(
                                &self.gpu_cull.cluster_indirect_buf,
                                ((slot_start + s) as u64) * INDIRECT_ARGS_STRIDE,
                            );
                            batch_stats.draw_calls += 1;
                            batch_stats.indirect_cluster_draws += 1;
                        }
                    } else if let Some(ranges) = cluster_selections
                        .and_then(|s| s.get(idx))
                        .and_then(Option::as_ref)
                        && let Some(vg) = gpu_m.virtual_mesh.as_ref()
                    {
                        if ranges.is_empty() {
                            continue;
                        }
                        pass.set_index_buffer(vg.ib.slice(..), wgpu::IndexFormat::Uint32);
                        for r in ranges {
                            pass.draw_indexed(
                                r.first_index..(r.first_index + r.index_count),
                                0,
                                idx as u32..(idx as u32 + 1),
                            );
                            batch_stats.draw_calls += 1;
                        }
                    } else {
                        pass.set_index_buffer(gpu_m.ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..gpu_m.index_count, 0, idx as u32..(idx as u32 + 1));
                        batch_stats.draw_calls += 1;
                    }
                }
                DrawBuffer::Skinned {
                    entity_id: eid,
                    first_index,
                    index_count,
                } => {
                    let gpu_sk = &self.skinned_meshes[eid];
                    pass.set_vertex_buffer(0, gpu_sk.vb.slice(..));
                    pass.set_index_buffer(gpu_sk.ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        *first_index..(*first_index + *index_count),
                        0,
                        idx as u32..(idx as u32 + 1),
                    );
                    batch_stats.draw_calls += 1;
                }
                DrawBuffer::Vfx => continue,
            }
        }
        let _ = G_ALBEDO_METAL_FORMAT;
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_forward_subset_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        color_view: &wgpu::TextureView,
        normal_rough_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        load_color: wgpu::LoadOp<wgpu::Color>,
        load_nr: wgpu::LoadOp<wgpu::Color>,
        load_depth: wgpu::LoadOp<f32>,
        draw_skybox: bool,
        draw_clouds: bool,
        items: &[DrawItem],
        filter: impl Fn(&DrawItem) -> bool,
        cluster_selections: Option<&[Option<Vec<ClusterRange>>]>,
    ) {
        let format = HDR_COLOR_FORMAT;
        let pipes = &self.color_pipelines[&format];
        let opaque_pipe = &pipes.opaque;
        let opaque_ds_pipe = &pipes.opaque_ds;
        let sprite_pipe = &pipes.sprite;
        let group3_bg = &self
            .group3_cache
            .as_ref()
            .expect("prepare_ibl_and_group3 must run before encode_forward_subset_pass")
            .1;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_color,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: normal_rough_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: load_nr,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: load_depth,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.frame_bg, &[]);
        pass.set_bind_group(1, &self.draws_bg, &[]);
        pass.set_bind_group(3, group3_bg, &[]);
        #[derive(PartialEq, Eq)]
        enum ActivePipe<'a> {
            Opaque,
            OpaqueDs,
            Sprite,
            TilemapLit2d,
            SpriteLit2d,
            Custom(&'a str),
            CustomBlend(&'a str),
        }
        let mut active_pipe: Option<ActivePipe<'_>> = None;
        let mut group3_is_light2d = false;
        for (idx, item) in items.iter().enumerate() {
            if !item.in_camera_frustum || !filter(item) {
                continue;
            }
            let desired = if item.is_lit_2d {
                if item.is_alpha_2d {
                    ActivePipe::SpriteLit2d
                } else {
                    ActivePipe::TilemapLit2d
                }
            } else if item.is_alpha_2d {
                if let Some(ref sk) = item.custom_shader_key
                    && self
                        .custom_blend_pipelines
                        .get(&(sk.clone(), format))
                        .is_some_and(Option::is_some)
                {
                    ActivePipe::CustomBlend(sk.as_str())
                } else {
                    ActivePipe::Sprite
                }
            } else if let Some(ref sk) = item.custom_shader_key
                && self
                    .custom_pipelines
                    .get(&(sk.clone(), format))
                    .is_some_and(Option::is_some)
            {
                ActivePipe::Custom(sk.as_str())
            } else if item.double_sided {
                ActivePipe::OpaqueDs
            } else {
                ActivePipe::Opaque
            };
            let needs_light2d_bg =
                matches!(desired, ActivePipe::TilemapLit2d | ActivePipe::SpriteLit2d);
            if needs_light2d_bg != group3_is_light2d {
                if needs_light2d_bg {
                    pass.set_bind_group(3, self.light2d.bind_group(), &[]);
                } else {
                    pass.set_bind_group(3, group3_bg, &[]);
                }
                group3_is_light2d = needs_light2d_bg;
            }
            if active_pipe.as_ref() != Some(&desired) {
                match desired {
                    ActivePipe::Opaque => pass.set_pipeline(opaque_pipe),
                    ActivePipe::OpaqueDs => pass.set_pipeline(opaque_ds_pipe),
                    ActivePipe::Sprite => pass.set_pipeline(sprite_pipe),
                    ActivePipe::TilemapLit2d => {
                        let pipe = &self
                            .light2d
                            .pipelines_for(format)
                            .expect("light2d pipeline ensured")
                            .tilemap;
                        pass.set_pipeline(pipe);
                    }
                    ActivePipe::SpriteLit2d => {
                        let pipe = &self
                            .light2d
                            .pipelines_for(format)
                            .expect("light2d pipeline ensured")
                            .sprite;
                        pass.set_pipeline(pipe);
                    }
                    ActivePipe::Custom(sk) => {
                        let pipe = self
                            .custom_pipelines
                            .get(&(sk.to_string(), format))
                            .and_then(Option::as_ref)
                            .expect("checked custom pipeline presence");
                        pass.set_pipeline(pipe);
                    }
                    ActivePipe::CustomBlend(sk) => {
                        let pipe = self
                            .custom_blend_pipelines
                            .get(&(sk.to_string(), format))
                            .and_then(Option::as_ref)
                            .expect("checked custom blend pipeline presence");
                        pass.set_pipeline(pipe);
                    }
                }
                active_pipe = Some(desired);
            }
            let mat_bg = &self.material_bgs[&item.material_key];
            pass.set_bind_group(2, mat_bg, &[]);
            match &item.buffer {
                DrawBuffer::Static(mesh_key) => {
                    let gpu_m = &self.meshes[mesh_key];
                    pass.set_vertex_buffer(0, gpu_m.vb.slice(..));
                    if let Some(ranges) = cluster_selections
                        .and_then(|s| s.get(idx))
                        .and_then(Option::as_ref)
                        && let Some(vg) = gpu_m.virtual_mesh.as_ref()
                    {
                        if ranges.is_empty() {
                            continue;
                        }
                        pass.set_index_buffer(vg.ib.slice(..), wgpu::IndexFormat::Uint32);
                        for r in ranges {
                            pass.draw_indexed(
                                r.first_index..(r.first_index + r.index_count),
                                0,
                                idx as u32..(idx as u32 + 1),
                            );
                        }
                    } else {
                        pass.set_index_buffer(gpu_m.ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..gpu_m.index_count, 0, idx as u32..(idx as u32 + 1));
                    }
                }
                DrawBuffer::Skinned {
                    entity_id: eid,
                    first_index,
                    index_count,
                } => {
                    let gpu_sk = &self.skinned_meshes[eid];
                    pass.set_vertex_buffer(0, gpu_sk.vb.slice(..));
                    pass.set_index_buffer(gpu_sk.ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        *first_index..(*first_index + *index_count),
                        0,
                        idx as u32..(idx as u32 + 1),
                    );
                }
                DrawBuffer::Vfx => {
                    let Some(gm) = self.vfx_mesh.as_ref() else {
                        continue;
                    };
                    pass.set_vertex_buffer(0, gm.vb.slice(..));
                    pass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..gm.index_count, 0, idx as u32..(idx as u32 + 1));
                }
            }
        }
        if draw_skybox {
            self.skybox.draw(&mut pass, format);
        }
        if draw_clouds {
            self.clouds.draw(&mut pass);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_color_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        normal_rough_view: Option<&wgpu::TextureView>,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        clear: wgpu::Color,
        draw_skybox: bool,
        items: &[DrawItem],
        cluster_selections: Option<&[Option<Vec<ClusterRange>>]>,
        cull_plan: Option<&InstancedCullPlan>,
        cluster_indirect: Option<&[Option<(usize, usize)>]>,
        batch_stats: &mut RenderBatchStats,
    ) {
        let pipes = &self.color_pipelines[&format];
        let opaque_pipe = &pipes.opaque;
        let opaque_ds_pipe = &pipes.opaque_ds;
        let trans_pipe = &pipes.trans;
        let trans_ds_pipe = &pipes.trans_ds;
        let sprite_pipe = &pipes.sprite;
        let group3_bg = &self
            .group3_cache
            .as_ref()
            .expect("prepare_ibl_and_group3 must run before encode_color_pass")
            .1;
        let single_att = [Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear),
                store: wgpu::StoreOp::Store,
            },
        })];
        let mrt_att = normal_rough_view.map(|nr_view| {
            [
                Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: nr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // Clear b < 0.0 so sky/unlit pixels are skipped by SSAO and SSR.
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: -1.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ]
        });
        let color_attachments: &[Option<wgpu::RenderPassColorAttachment<'_>>] = match &mrt_att {
            Some(att) => att,
            None => &single_att,
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-color-pass"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.frame_bg, &[]);
        pass.set_bind_group(1, &self.draws_bg, &[]);
        pass.set_bind_group(3, group3_bg, &[]);
        #[derive(PartialEq, Eq)]
        enum ActivePipe<'a> {
            Opaque,
            OpaqueDs,
            Trans,
            TransDs,
            Sprite,
            TilemapLit2d,
            SpriteLit2d,
            Custom(&'a str),
            CustomBlend(&'a str),
        }
        let mut active_pipe: Option<ActivePipe<'_>> = Some(ActivePipe::Opaque);
        let mut group3_is_light2d = false;
        let mut g1_is_culled = false;
        let mut skybox_drawn = !draw_skybox;
        pass.set_pipeline(opaque_pipe);
        for (idx, item) in items.iter().enumerate() {
            let batch_id_opt = cull_plan.and_then(|p| p.batch_of_item[idx]);
            if batch_id_opt.is_none() && !item.in_camera_frustum {
                continue;
            }
            if let Some(plan) = cull_plan
                && let Some(bid) = batch_id_opt
                && idx != plan.batches[bid].start_idx
            {
                continue;
            }
            if !skybox_drawn && (item.is_translucent_3d || item.is_alpha_2d) {
                self.skybox.draw(&mut pass, format);
                skybox_drawn = true;
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(
                    1,
                    if g1_is_culled {
                        &self.gpu_cull.culled_draws_bg
                    } else {
                        &self.draws_bg
                    },
                    &[],
                );
                pass.set_bind_group(3, group3_bg, &[]);
                group3_is_light2d = false;
                active_pipe = None;
            }
            let desired = if item.is_lit_2d {
                if item.is_alpha_2d {
                    ActivePipe::SpriteLit2d
                } else {
                    ActivePipe::TilemapLit2d
                }
            } else if item.is_alpha_2d {
                if let Some(ref sk) = item.custom_shader_key
                    && self
                        .custom_blend_pipelines
                        .get(&(sk.clone(), format))
                        .is_some_and(Option::is_some)
                {
                    ActivePipe::CustomBlend(sk.as_str())
                } else {
                    ActivePipe::Sprite
                }
            } else if item.is_translucent_3d {
                if let Some(ref sk) = item.custom_shader_key
                    && self
                        .custom_blend_pipelines
                        .get(&(sk.clone(), format))
                        .is_some_and(Option::is_some)
                {
                    ActivePipe::CustomBlend(sk.as_str())
                } else if item.double_sided {
                    ActivePipe::TransDs
                } else {
                    ActivePipe::Trans
                }
            } else if let Some(ref sk) = item.custom_shader_key
                && self
                    .custom_pipelines
                    .get(&(sk.clone(), format))
                    .is_some_and(Option::is_some)
            {
                ActivePipe::Custom(sk.as_str())
            } else if item.double_sided {
                ActivePipe::OpaqueDs
            } else {
                ActivePipe::Opaque
            };
            let needs_light2d_bg =
                matches!(desired, ActivePipe::TilemapLit2d | ActivePipe::SpriteLit2d);
            if needs_light2d_bg != group3_is_light2d {
                if needs_light2d_bg {
                    pass.set_bind_group(3, self.light2d.bind_group(), &[]);
                } else {
                    pass.set_bind_group(3, group3_bg, &[]);
                }
                group3_is_light2d = needs_light2d_bg;
            }
            if active_pipe.as_ref() != Some(&desired) {
                match desired {
                    ActivePipe::Opaque => pass.set_pipeline(opaque_pipe),
                    ActivePipe::OpaqueDs => pass.set_pipeline(opaque_ds_pipe),
                    ActivePipe::Trans => pass.set_pipeline(trans_pipe),
                    ActivePipe::TransDs => pass.set_pipeline(trans_ds_pipe),
                    ActivePipe::Sprite => pass.set_pipeline(sprite_pipe),
                    ActivePipe::TilemapLit2d => {
                        let pipe = &self
                            .light2d
                            .pipelines_for(format)
                            .expect("light2d pipeline ensured")
                            .tilemap;
                        pass.set_pipeline(pipe);
                    }
                    ActivePipe::SpriteLit2d => {
                        let pipe = &self
                            .light2d
                            .pipelines_for(format)
                            .expect("light2d pipeline ensured")
                            .sprite;
                        pass.set_pipeline(pipe);
                    }
                    ActivePipe::Custom(sk) => {
                        let pipe = self
                            .custom_pipelines
                            .get(&(sk.to_string(), format))
                            .and_then(Option::as_ref)
                            .expect("checked custom pipeline presence");
                        pass.set_pipeline(pipe);
                    }
                    ActivePipe::CustomBlend(sk) => {
                        let pipe = self
                            .custom_blend_pipelines
                            .get(&(sk.to_string(), format))
                            .and_then(Option::as_ref)
                            .expect("checked custom blend pipeline presence");
                        pass.set_pipeline(pipe);
                    }
                }
                active_pipe = Some(desired);
            }
            let mat_bg = &self.material_bgs[&item.material_key];
            pass.set_bind_group(2, mat_bg, &[]);
            if let Some(plan) = cull_plan
                && let Some(bid) = batch_id_opt
            {
                let b = &plan.batches[bid];
                let gpu_m = &self.meshes[&b.mesh_key];
                pass.set_vertex_buffer(0, gpu_m.vb.slice(..));
                pass.set_index_buffer(gpu_m.ib.slice(..), wgpu::IndexFormat::Uint32);
                if self.indirect_first_instance || b.base_instance == 0 {
                    if !g1_is_culled {
                        pass.set_bind_group(1, &self.gpu_cull.culled_draws_bg, &[]);
                        g1_is_culled = true;
                    }
                    pass.draw_indexed_indirect(
                        &self.gpu_cull.indirect_buf,
                        (bid as u64) * INDIRECT_ARGS_STRIDE,
                    );
                    batch_stats.indirect_batches += 1;
                } else {
                    if g1_is_culled {
                        pass.set_bind_group(1, &self.draws_bg, &[]);
                        g1_is_culled = false;
                    }
                    pass.draw_indexed(
                        0..b.index_count,
                        0,
                        b.start_idx as u32..(b.start_idx as u32 + b.count),
                    );
                }
                batch_stats.draw_calls += 1;
                batch_stats.instanced_batches += 1;
                continue;
            }
            if g1_is_culled {
                pass.set_bind_group(1, &self.draws_bg, &[]);
                g1_is_culled = false;
            }
            match &item.buffer {
                DrawBuffer::Static(mesh_key) => {
                    let gpu_m = &self.meshes[mesh_key];
                    pass.set_vertex_buffer(0, gpu_m.vb.slice(..));
                    if let Some((slot_start, slot_count)) = cluster_indirect
                        .and_then(|s| s.get(idx))
                        .and_then(Option::as_ref)
                        .copied()
                        && let Some(vg) = gpu_m.virtual_mesh.as_ref()
                        && (self.indirect_first_instance || idx == 0)
                    {
                        pass.set_index_buffer(vg.ib.slice(..), wgpu::IndexFormat::Uint32);
                        for s in 0..slot_count {
                            pass.draw_indexed_indirect(
                                &self.gpu_cull.cluster_indirect_buf,
                                ((slot_start + s) as u64) * INDIRECT_ARGS_STRIDE,
                            );
                            batch_stats.draw_calls += 1;
                            batch_stats.indirect_cluster_draws += 1;
                        }
                    } else if let Some(ranges) = cluster_selections
                        .and_then(|s| s.get(idx))
                        .and_then(Option::as_ref)
                        && let Some(vg) = gpu_m.virtual_mesh.as_ref()
                    {
                        if ranges.is_empty() {
                            continue;
                        }
                        pass.set_index_buffer(vg.ib.slice(..), wgpu::IndexFormat::Uint32);
                        for r in ranges {
                            pass.draw_indexed(
                                r.first_index..(r.first_index + r.index_count),
                                0,
                                idx as u32..(idx as u32 + 1),
                            );
                            batch_stats.draw_calls += 1;
                        }
                    } else {
                        pass.set_index_buffer(gpu_m.ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..gpu_m.index_count, 0, idx as u32..(idx as u32 + 1));
                        batch_stats.draw_calls += 1;
                    }
                }
                DrawBuffer::Skinned {
                    entity_id: eid,
                    first_index,
                    index_count,
                } => {
                    let gpu_sk = &self.skinned_meshes[eid];
                    pass.set_vertex_buffer(0, gpu_sk.vb.slice(..));
                    pass.set_index_buffer(gpu_sk.ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(
                        *first_index..(*first_index + *index_count),
                        0,
                        idx as u32..(idx as u32 + 1),
                    );
                    batch_stats.draw_calls += 1;
                }
                DrawBuffer::Vfx => {
                    let Some(gm) = self.vfx_mesh.as_ref() else {
                        continue;
                    };
                    pass.set_vertex_buffer(0, gm.vb.slice(..));
                    pass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..gm.index_count, 0, idx as u32..(idx as u32 + 1));
                    batch_stats.draw_calls += 1;
                }
            };
        }
        if !skybox_drawn {
            self.skybox.draw(&mut pass, format);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dxr_for_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        setup: &FrameSetup,
        dxr_cfg: &DxrConfig,
        items: &[DrawItem],
        prev_view_proj: Mat4,
        pack_dlss_rr: bool,
        width: u32,
        height: u32,
    ) {
        if !self.dxr_supported {
            return;
        }
        struct SkinnedDxrScratch {
            mesh_key: String,
            entity_id: String,
            positions: Vec<[f32; 3]>,
            normals: Vec<[f32; 3]>,
            uvs: Vec<[f32; 2]>,
            colors: Vec<[f32; 4]>,
            indices: Vec<u32>,
            first_index: u32,
            index_count: u32,
            model: Mat4,
            normal_mat: Mat4,
            base_color: [f32; 4],
            emissive: [f32; 3],
            metallic: f32,
            roughness: f32,
            albedo_tex_key: Option<String>,
            mr_tex_key: Option<String>,
            emissive_tex_key: Option<String>,
            is_custom_shader: bool,
            alpha_mode: u8,
            alpha_cutoff: f32,
            has_emissive_map: bool,
            emissive_coverage: f32,
            emissive_mean_rgb: [f32; 3],
        }
        let textures = &self.textures;
        let em_stats = |key: &str| -> (bool, f32, [f32; 3]) {
            if key.starts_with("__") {
                return (false, 1.0, [1.0, 1.0, 1.0]);
            }
            if let Some(t) = textures.get(key) {
                (true, t.active_luma_fraction, t.mean_linear_rgb)
            } else {
                (false, 1.0, [1.0, 1.0, 1.0])
            }
        };
        let mut skinned_scratch: Vec<SkinnedDxrScratch> = Vec::new();
        for item in items {
            if item.is_alpha_2d || item.is_unlit_2d || item.is_lit_2d || item.is_translucent_3d {
                continue;
            }
            if let DrawBuffer::Skinned {
                ref entity_id,
                first_index,
                index_count,
            } = item.buffer
                && let Some(sk) = self.skinned_meshes.get(entity_id)
            {
                let start = first_index as usize;
                let end = (start + index_count as usize).min(sk.indices.len());
                if end <= start {
                    continue;
                }
                let (has_em, em_cov, em_mean) = em_stats(&item.material_key.emissive);
                skinned_scratch.push(SkinnedDxrScratch {
                    mesh_key: format!("__skin:{entity_id}:{first_index}:{index_count}"),
                    entity_id: entity_id.clone(),
                    positions: sk.scratch_verts.iter().map(|v| v.pos).collect(),
                    normals: sk.scratch_verts.iter().map(|v| v.normal).collect(),
                    uvs: sk.scratch_verts.iter().map(|v| v.uv).collect(),
                    colors: sk.scratch_verts.iter().map(|v| v.color).collect(),
                    indices: sk.indices[start..end].to_vec(),
                    first_index,
                    index_count: (end - start) as u32,
                    model: Mat4::from_cols_array_2d(&item.uniform.model),
                    normal_mat: Mat4::from_cols_array_2d(&item.uniform.normal_mat),
                    base_color: item.uniform.base_color,
                    emissive: [
                        item.uniform.emissive_factor[0],
                        item.uniform.emissive_factor[1],
                        item.uniform.emissive_factor[2],
                    ],
                    metallic: item.uniform.pbr_flags[0],
                    roughness: item.uniform.pbr_flags[1],
                    albedo_tex_key: (!item.material_key.albedo.starts_with("__"))
                        .then(|| item.material_key.albedo.clone()),
                    mr_tex_key: (!item.material_key.mr.starts_with("__"))
                        .then(|| item.material_key.mr.clone()),
                    emissive_tex_key: (!item.material_key.emissive.starts_with("__"))
                        .then(|| item.material_key.emissive.clone()),
                    is_custom_shader: item.custom_shader_key.is_some(),
                    alpha_mode: ((item.uniform.entity_id_pad[2] >> 16) & 3) as u8,
                    alpha_cutoff: (item.uniform.entity_id_pad[2] & 0xFFFF) as f32 / 65535.0,
                    has_emissive_map: has_em,
                    emissive_coverage: em_cov,
                    emissive_mean_rgb: em_mean,
                });
            }
        }
        let meshes = &self.meshes;
        let skinned_meshes = &self.skinned_meshes;
        let mut draws: Vec<DxrMeshDraw<'_>> = items
            .iter()
            .filter_map(|item| {
                if item.is_alpha_2d || item.is_unlit_2d || item.is_lit_2d || item.is_translucent_3d
                {
                    return None;
                }
                let DrawBuffer::Static(ref mesh_key) = item.buffer else {
                    return None;
                };
                let gm = meshes.get(mesh_key)?;
                let (has_em, em_cov, em_mean) = em_stats(&item.material_key.emissive);
                Some(DxrMeshDraw {
                    mesh_key: mesh_key.as_str(),
                    vb: &gm.vb,
                    ib: &gm.ib,
                    positions: &gm.cpu_positions,
                    normals: &gm.cpu_normals,
                    uvs: &gm.cpu_uvs,
                    colors: &gm.cpu_colors,
                    indices: &gm.cpu_indices,
                    first_index: 0,
                    index_count: gm.index_count,
                    is_dynamic: false,
                    model: Mat4::from_cols_array_2d(&item.uniform.model),
                    normal_mat: Mat4::from_cols_array_2d(&item.uniform.normal_mat),
                    base_color: item.uniform.base_color,
                    emissive: [
                        item.uniform.emissive_factor[0],
                        item.uniform.emissive_factor[1],
                        item.uniform.emissive_factor[2],
                    ],
                    metallic: item.uniform.pbr_flags[0],
                    roughness: item.uniform.pbr_flags[1],
                    albedo_tex_key: (!item.material_key.albedo.starts_with("__"))
                        .then_some(item.material_key.albedo.as_str()),
                    mr_tex_key: (!item.material_key.mr.starts_with("__"))
                        .then_some(item.material_key.mr.as_str()),
                    emissive_tex_key: (!item.material_key.emissive.starts_with("__"))
                        .then_some(item.material_key.emissive.as_str()),
                    is_custom_shader: item.custom_shader_key.is_some(),
                    alpha_mode: ((item.uniform.entity_id_pad[2] >> 16) & 3) as u8,
                    alpha_cutoff: (item.uniform.entity_id_pad[2] & 0xFFFF) as f32 / 65535.0,
                    has_emissive_map: has_em,
                    emissive_coverage: em_cov,
                    emissive_mean_rgb: em_mean,
                })
            })
            .collect();
        for sd in &skinned_scratch {
            if let Some(sk) = skinned_meshes.get(&sd.entity_id) {
                draws.push(DxrMeshDraw {
                    mesh_key: sd.mesh_key.as_str(),
                    vb: &sk.vb,
                    ib: &sk.ib,
                    positions: &sd.positions,
                    normals: &sd.normals,
                    uvs: &sd.uvs,
                    colors: &sd.colors,
                    indices: &sd.indices,
                    first_index: sd.first_index,
                    index_count: sd.index_count,
                    is_dynamic: true,
                    model: sd.model,
                    normal_mat: sd.normal_mat,
                    base_color: sd.base_color,
                    emissive: sd.emissive,
                    metallic: sd.metallic,
                    roughness: sd.roughness,
                    albedo_tex_key: sd.albedo_tex_key.as_deref(),
                    mr_tex_key: sd.mr_tex_key.as_deref(),
                    emissive_tex_key: sd.emissive_tex_key.as_deref(),
                    is_custom_shader: sd.is_custom_shader,
                    alpha_mode: sd.alpha_mode,
                    alpha_cutoff: sd.alpha_cutoff,
                    has_emissive_map: sd.has_emissive_map,
                    emissive_coverage: sd.emissive_coverage,
                    emissive_mean_rgb: sd.emissive_mean_rgb,
                });
            }
        }
        let ibl_enabled = setup.ibl_cfg.as_ref().is_some_and(|c| c.enabled);
        let tex_lookup = |key: &str| textures.get(key).map(|t| t.rgba_512.as_slice());
        let pfx_t = self.postfx.targets();
        self.dxr.encode_trace_and_apply(
            &self.device,
            &self.queue,
            encoder,
            dxr_cfg,
            &draws,
            &setup.all_lights,
            setup.view_proj,
            prev_view_proj,
            setup.camera_pos,
            setup.sun_dir_to_sun,
            setup.sun_color_intensity,
            setup.has_sun,
            setup.sky_color,
            setup.ambient_color,
            setup.ambient_intensity,
            setup.camera_far,
            setup.ocean_cfg.as_ref().map(|o| o.water_level),
            &self.ibl.prefilter_view,
            &self.ibl.sampler,
            self.ibl.generation,
            ibl_enabled,
            setup.shadow_uniforms.ibl_params,
            setup.fog_color_density,
            &tex_lookup,
            &pfx_t.hdr_color,
            &pfx_t.hdr_color_view,
            &pfx_t.g_normal_rough_view,
            &pfx_t.hdr_depth_view,
            setup
                .deferred_active
                .then(|| &self.deferred.targets().albedo_metal_view),
            pfx_t.generation,
            pack_dlss_rr,
            width,
            height,
        );
    }

    fn build_instanced_cull_plan(
        &self,
        items: &[DrawItem],
        cluster_selections: Option<&[Option<Vec<ClusterRange>>]>,
        gpu_cull_enabled: bool,
    ) -> (
        Option<InstancedCullPlan>,
        Vec<GpuCullInstance>,
        Vec<u32>,
        Vec<DrawIndexedIndirectArgsPod>,
    ) {
        if !gpu_cull_enabled || items.is_empty() {
            return (None, Vec::new(), Vec::new(), Vec::new());
        }
        let mut batches: Vec<GpuInstBatch> = Vec::new();
        let mut batch_of_item: Vec<Option<usize>> = vec![None; items.len()];
        let mut instances: Vec<GpuCullInstance> = Vec::new();
        let mut batch_bases: Vec<u32> = Vec::new();
        let mut init_args: Vec<DrawIndexedIndirectArgsPod> = Vec::new();

        fn is_batchable<'a>(
            idx: usize,
            item: &'a DrawItem,
            cluster_selections: Option<&[Option<Vec<ClusterRange>>]>,
        ) -> Option<&'a str> {
            if item.is_alpha_2d || item.is_unlit_2d || item.is_lit_2d || item.is_translucent_3d {
                return None;
            }
            if cluster_selections
                .and_then(|s| s.get(idx))
                .and_then(Option::as_ref)
                .is_some()
            {
                return None;
            }
            match &item.buffer {
                DrawBuffer::Static(mk) => Some(mk.as_str()),
                _ => None,
            }
        }

        let mut i = 0usize;
        while i < items.len() {
            let Some(mk) = is_batchable(i, &items[i], cluster_selections) else {
                i += 1;
                continue;
            };
            let mut j = i + 1;
            while j < items.len() {
                if let Some(mk2) = is_batchable(j, &items[j], cluster_selections)
                    && mk2 == mk
                    && items[j].material_key == items[i].material_key
                    && items[j].double_sided == items[i].double_sided
                    && items[j].custom_shader_key == items[i].custom_shader_key
                {
                    j += 1;
                } else {
                    break;
                }
            }
            let count = j - i;
            if count >= 2 {
                let bid = batches.len();
                let base = instances.len() as u32;
                let index_count = self.meshes[mk].index_count;
                batches.push(GpuInstBatch {
                    mesh_key: mk.to_string(),
                    start_idx: i,
                    count: count as u32,
                    base_instance: base,
                    index_count,
                });
                batch_bases.push(base);
                init_args.push(DrawIndexedIndirectArgsPod {
                    index_count,
                    instance_count: 0,
                    first_index: 0,
                    base_vertex: 0,
                    first_instance: base,
                });
                for (k, item) in items.iter().enumerate().take(j).skip(i) {
                    batch_of_item[k] = Some(bid);
                    let sphere = match item.world_aabb {
                        Some((mn, mx)) => {
                            let c = [
                                (mn[0] + mx[0]) * 0.5,
                                (mn[1] + mx[1]) * 0.5,
                                (mn[2] + mx[2]) * 0.5,
                            ];
                            let dx = (mx[0] - mn[0]) * 0.5;
                            let dy = (mx[1] - mn[1]) * 0.5;
                            let dz = (mx[2] - mn[2]) * 0.5;
                            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(0.01);
                            [c[0], c[1], c[2], r]
                        }
                        None => [0.0, 0.0, 0.0, 0.0],
                    };
                    instances.push(GpuCullInstance {
                        sphere_center_radius: sphere,
                        batch_id: bid as u32,
                        draw_idx: k as u32,
                        _pad0: 0,
                        _pad1: 0,
                    });
                }
            }
            i = j;
        }
        if batches.is_empty() {
            (None, Vec::new(), Vec::new(), Vec::new())
        } else {
            (
                Some(InstancedCullPlan {
                    batches,
                    batch_of_item,
                }),
                instances,
                batch_bases,
                init_args,
            )
        }
    }

    fn build_cluster_indirect_inputs(
        &self,
        items: &[DrawItem],
        cluster_selections: Option<&[Option<Vec<ClusterRange>>]>,
        gpu_cull_enabled: bool,
    ) -> (Vec<GpuClusterInput>, Vec<Option<(usize, usize)>>) {
        if !gpu_cull_enabled {
            return (Vec::new(), vec![None; items.len()]);
        }
        let Some(sels) = cluster_selections else {
            return (Vec::new(), vec![None; items.len()]);
        };
        let mut inputs = Vec::new();
        let mut slots = vec![None; items.len()];
        for (idx, item) in items.iter().enumerate() {
            if sels.get(idx).and_then(Option::as_ref).is_none() {
                continue;
            }
            let DrawBuffer::Static(ref mk) = item.buffer else {
                continue;
            };
            let Some(vg) = self.meshes.get(mk).and_then(|g| g.virtual_mesh.as_ref()) else {
                continue;
            };
            if vg.mesh.clusters.is_empty() {
                continue;
            }
            let model = Mat4::from_cols_array_2d(&item.uniform.model);
            let max_scale = model
                .x_axis
                .truncate()
                .length()
                .max(model.y_axis.truncate().length())
                .max(model.z_axis.truncate().length())
                .max(1e-5);
            let start = inputs.len();
            for c in &vg.mesh.clusters {
                let wc = model.transform_point3(Vec3::from_array(c.center));
                let wr = c.radius * max_scale;
                let slot_idx = inputs.len() as u32;
                let pack = |li: usize| {
                    let l = c.lods[li];
                    [
                        l.index_offset,
                        l.index_count,
                        (l.geom_error_m * max_scale).to_bits(),
                        0,
                    ]
                };
                inputs.push(GpuClusterInput {
                    sphere_center_radius: [wc.x, wc.y, wc.z, wr],
                    lod0: pack(0),
                    lod1: pack(1),
                    lod2: pack(2),
                    meta: [idx as u32, slot_idx, 0, 0],
                });
            }
            slots[idx] = Some((start, vg.mesh.clusters.len()));
        }
        (inputs, slots)
    }

    pub fn set_selected_entity(&mut self, id: Option<String>) {
        self.selected_entity_id = id;
    }

    fn resolve_lut_key(&mut self, world: &World, lut_asset: Option<&str>) -> Option<String> {
        let raw = lut_asset?;
        let rel_path = if let Some(a) = world.scene.assets.get(raw) {
            let norm = normalize_asset_source(&a.path);
            self.known_asset_aliases
                .entry(raw.to_string())
                .or_default()
                .insert(norm);
            a.path.as_str()
        } else {
            raw
        };
        if !Self::is_safe_relative_path(rel_path) {
            return None;
        }
        let resolved_source = normalize_asset_source(rel_path);
        let dep_rev = self.residency_tracker.dependency_revision(&resolved_source);
        let typed_key = TypedAssetKey::new(
            self.project_generation,
            AssetCacheKind::Lut3d,
            &resolved_source,
            0,
            dep_rev,
        );
        let key = typed_key.to_cache_id();
        if self.lut_cache.contains_key(&key) {
            self.residency_tracker.touch(&typed_key, self.frame_counter);
            return Some(key);
        }
        if !self
            .residency_tracker
            .can_attempt(&typed_key, self.frame_counter)
        {
            return None;
        }
        let root = self.project_root.as_ref()?;
        let full = root.join(&resolved_source);
        let text = match std::fs::read_to_string(&full) {
            Ok(t) => t,
            Err(e) => {
                self.residency_tracker
                    .mark_failed(typed_key, e.to_string(), self.frame_counter);
                return None;
            }
        };
        let cube = match parse_cube_lut(&text) {
            Ok(c) => c,
            Err(e) => {
                self.residency_tracker
                    .mark_failed(typed_key, e, self.frame_counter);
                return None;
            }
        };
        let size = cube.size;
        let (tex, view) = upload_lut_texture(&self.device, &self.queue, &key, &cube);
        let gpu_bytes = u64::from(size).pow(3) * 16;
        self.residency_tracker.mark_resident(
            typed_key,
            text.len() as u64,
            gpu_bytes,
            self.frame_counter,
        );
        self.lut_cache.insert(key.clone(), (tex, view, size));
        Some(key)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_splat_terrains(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        setup: &FrameSetup,
        color_view: &wgpu::TextureView,
        normal_rough_view: Option<&wgpu::TextureView>,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) {
        self.terrain_splat
            .clear_for_scene_gen(world.scene_generation);
        let mut draw_specs: Vec<(String, TerrainSplatUniforms, [String; 4])> = Vec::new();
        for (eid, ent) in &world.entities {
            if !ent.alive || !ent.visible {
                continue;
            }
            let Some(Component::Terrain(tc)) = ent.components.get("terrain") else {
                continue;
            };
            if tc.splat_layers.is_empty() && !tc.triplanar_enabled {
                continue;
            }
            let mut hasher = DefaultHasher::new();
            eid.hash(&mut hasher);
            if let Ok(serialized) = serde_json::to_string(tc) {
                serialized.hash(&mut hasher);
            }
            let cached_grid = world.terrain_grids.get(eid);
            if let Some(g) = cached_grid {
                g.width.hash(&mut hasher);
                g.depth.hash(&mut hasher);
                g.size[0].to_bits().hash(&mut hasher);
                g.size[1].to_bits().hash(&mut hasher);
                for h in &g.heights {
                    h.to_bits().hash(&mut hasher);
                }
            }
            let key = format!("tsplat:{eid}:{:016x}", hasher.finish());
            if !self.terrain_splat.has_mesh(&key) {
                let owned_grid;
                let grid = if let Some(g) = cached_grid {
                    g
                } else {
                    owned_grid = zulvox_terrain::evaluate_terrain(tc);
                    &owned_grid
                };
                let tmesh = zulvox_terrain::build_terrain_mesh(grid, tc);
                if tmesh.positions.is_empty() || tmesh.indices.is_empty() {
                    continue;
                }
                let verts: Vec<TerrainSplatVertex> = (0..tmesh.positions.len())
                    .map(|i| TerrainSplatVertex {
                        pos: tmesh.positions[i],
                        normal: tmesh.normals[i],
                        uv: tmesh.uvs[i],
                        splat_weights: tmesh
                            .splat_weights
                            .get(i)
                            .copied()
                            .unwrap_or([1.0, 0.0, 0.0, 0.0]),
                        color: tmesh.colors[i],
                    })
                    .collect();
                self.terrain_splat
                    .insert_mesh(&self.device, key.clone(), &verts, &tmesh.indices);
            }
            let mut has_tex = [false; 4];
            let tex_keys: [String; 4] = std::array::from_fn(|i| {
                if let Some(layer) = tc.splat_layers.get(i)
                    && let Some(k) = self.resolve_mesh_map(world, layer.albedo_map.as_deref(), true)
                {
                    has_tex[i] = true;
                    k
                } else {
                    "__white".to_string()
                }
            });
            let pos = Vec3::from_array(ent.world_transform.position);
            let rot = Quat::from_xyzw(
                ent.world_transform.rotation[0],
                ent.world_transform.rotation[1],
                ent.world_transform.rotation[2],
                ent.world_transform.rotation[3],
            )
            .normalize();
            let scale = Vec3::from_array(ent.world_transform.scale);
            let model = Mat4::from_scale_rotation_translation(scale, rot, pos);
            let sun_dir = if setup.has_sun {
                (-setup.sun_dir_to_sun).to_array()
            } else {
                [-0.4, -0.8, -0.3]
            };
            let sun_color = [
                setup.sun_color_intensity[0],
                setup.sun_color_intensity[1],
                setup.sun_color_intensity[2],
            ];
            let fog_color = [
                setup.fog_color_density[0],
                setup.fog_color_density[1],
                setup.fog_color_density[2],
            ];
            let uniforms = TerrainSplatPass::build_uniforms(
                setup.view_proj,
                model,
                setup.camera_pos,
                sun_dir,
                sun_color,
                setup.sun_color_intensity[3],
                setup.ambient_color,
                setup.ambient_intensity,
                fog_color,
                setup.fog_color_density[3],
                tc,
                has_tex,
            );
            draw_specs.push((key, uniforms, tex_keys));
        }
        if draw_specs.is_empty() {
            return;
        }
        let fallback_view = &self.textures["__white"].view;
        let draws: Vec<(String, TerrainSplatUniforms, [&wgpu::TextureView; 4])> = draw_specs
            .into_iter()
            .map(|(k, u, tks)| {
                let views = std::array::from_fn(|i| {
                    self.textures
                        .get(&tks[i])
                        .map(|t| &t.view)
                        .unwrap_or(fallback_view)
                });
                (k, u, views)
            })
            .collect();
        self.terrain_splat.encode_all(
            &self.device,
            encoder,
            color_view,
            normal_rough_view,
            depth_view,
            format,
            &draws,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gpu_particles(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        setup: &FrameSetup,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        self.gpu_particles
            .clear_for_scene_gen(world.scene_generation);
        let mut specs: Vec<(
            String,
            [f32; 3],
            zulvox_contract::GpuParticlesComponent,
            String,
        )> = Vec::new();
        for (eid, ent) in &world.entities {
            if !ent.alive || !ent.visible {
                continue;
            }
            if let Some(Component::GpuParticles(gp)) = ent.components.get("gpuParticles")
                && gp.enabled
                && gp.count > 0
            {
                let tk = self
                    .resolve_mesh_map(world, gp.texture.as_deref(), true)
                    .unwrap_or_else(|| "__white".to_string());
                specs.push((eid.clone(), ent.world_transform.position, gp.clone(), tk));
            }
        }
        if specs.is_empty() {
            return;
        }
        let fallback_view = &self.textures["__white"].view;
        let items: Vec<(
            String,
            [f32; 3],
            zulvox_contract::GpuParticlesComponent,
            &wgpu::TextureView,
        )> = specs
            .into_iter()
            .map(|(eid, pos, cfg, tk)| {
                let tv = self
                    .textures
                    .get(&tk)
                    .map(|t| &t.view)
                    .unwrap_or(fallback_view);
                (eid, pos, cfg, tv)
            })
            .collect();
        self.gpu_particles.encode_all(
            &self.device,
            &self.queue,
            encoder,
            color_view,
            depth_view,
            format,
            width,
            height,
            setup.view_proj,
            setup.camera_right,
            setup.camera_up,
            setup.camera_near,
            setup.camera_far,
            setup.camera_ortho,
            setup.time_s,
            &items,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_outlines(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        setup: &FrameSetup,
        items: &[DrawItem],
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) {
        let mut specs: Vec<(OutlineDrawUniform, String, String)> = Vec::new();
        for item in items {
            let eid = &item.sort_key.2;
            let Some(ent) = world.entities.get(eid) else {
                continue;
            };
            if !ent.alive || !ent.visible {
                continue;
            }
            let explicit = ent
                .components
                .get("mesh")
                .and_then(|c| match c {
                    Component::Mesh(mc) => mc.outline.as_ref(),
                    _ => None,
                })
                .or_else(|| {
                    ent.components.get("sprite").and_then(|c| match c {
                        Component::Sprite(sc) => sc.outline.as_ref(),
                        _ => None,
                    })
                })
                .filter(|o| o.enabled);
            let is_selected = self.selected_entity_id.as_deref() == Some(eid.as_str());
            let (col_hex, width_px) = if let Some(o) = explicit {
                (o.color.as_str(), o.width_px)
            } else if is_selected {
                ("#f5b841", 2.5)
            } else {
                continue;
            };
            let DrawBuffer::Static(ref mesh_key) = item.buffer else {
                continue;
            };
            if !self.meshes.contains_key(mesh_key) {
                continue;
            }
            let col = parse_hex_color_linear(col_hex);
            let mvp = setup.view_proj * Mat4::from_cols_array_2d(&item.uniform.model);
            let tex_key = if ent.components.contains_key("sprite") {
                item.material_key.albedo.clone()
            } else {
                "__white".to_string()
            };
            specs.push((
                OutlineDrawUniform {
                    mvp: mvp.to_cols_array_2d(),
                    color_width: [col[0], col[1], col[2], (width_px.clamp(0.5, 16.0)) / 16.0],
                },
                mesh_key.clone(),
                tex_key,
            ));
        }
        if specs.is_empty() {
            return;
        }
        let fallback_view = &self.textures["__white"].view;
        let draws: Vec<(
            OutlineDrawUniform,
            &wgpu::Buffer,
            &wgpu::Buffer,
            u32,
            &wgpu::TextureView,
        )> = specs
            .iter()
            .filter_map(|(u, mk, tk)| {
                let tv = self
                    .textures
                    .get(tk)
                    .map(|t| &t.view)
                    .unwrap_or(fallback_view);
                self.meshes
                    .get(mk)
                    .map(|gm| (*u, &gm.vb, &gm.ib, gm.index_count, tv))
            })
            .collect();
        self.outline_pass.encode(
            &self.device,
            encoder,
            color_view,
            format,
            width,
            height,
            &draws,
        );
    }

    fn collect_fog_volumes(
        &self,
        world: &World,
        setup: &FrameSetup,
        width: u32,
        height: u32,
        apply_tonemap: bool,
    ) -> Option<FogVolumeUniforms> {
        let mut entries: Vec<(
            i32,
            &str,
            &zulvox_sim::EntityState,
            &zulvox_contract::FogVolumeComponent,
        )> = Vec::new();
        for (eid, ent) in &world.entities {
            if !ent.alive || !ent.visible {
                continue;
            }
            if let Some(Component::FogVolume(fv)) = ent.components.get("fogVolume")
                && fv.enabled
                && fv.density > 1e-5
            {
                entries.push((fv.priority, eid.as_str(), ent, fv));
            }
        }
        if entries.is_empty() {
            return None;
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        entries.truncate(MAX_FOG_VOLUMES);
        let is_2d = world.scene.meta.space == SceneSpace::TwoD;
        let mut uniforms = FogVolumeUniforms {
            inv_view_proj: setup.view_proj.inverse().to_cols_array_2d(),
            camera_pos: [
                setup.camera_pos[0],
                setup.camera_pos[1],
                setup.camera_pos[2],
                1.0,
            ],
            params: [
                width.max(1) as f32,
                height.max(1) as f32,
                if is_2d { 1.0 } else { 0.0 },
                entries.len() as f32,
            ],
            flags: [if apply_tonemap { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            volumes: [GpuFogVolume::default(); MAX_FOG_VOLUMES],
        };
        for (i, (_, _, ent, fv)) in entries.iter().enumerate() {
            uniforms.volumes[i] = GpuFogVolume::from_component(ent, fv);
        }
        Some(uniforms)
    }

    fn collect_decal_draws(
        &self,
        world: &World,
        setup: &FrameSetup,
        target_format: wgpu::TextureFormat,
    ) -> Vec<DecalDrawItem<'_>> {
        if world.scene.meta.space != SceneSpace::ThreeD {
            return Vec::new();
        }
        let mut entries: Vec<(
            i32,
            &str,
            &zulvox_sim::EntityState,
            &zulvox_contract::DecalComponent,
        )> = Vec::new();
        for (eid, ent) in &world.entities {
            if !ent.alive || !ent.visible {
                continue;
            }
            if let Some(Component::Decal(d)) = ent.components.get("decal") {
                entries.push((d.sort_order, eid.as_str(), ent, d));
            }
        }
        if entries.is_empty() {
            return Vec::new();
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        let inv_vp = setup.view_proj.inverse();
        let vp_cols = setup.view_proj.to_cols_array_2d();
        let inv_vp_cols = inv_vp.to_cols_array_2d();
        let apply_tonemap = if target_format == HDR_COLOR_FORMAT {
            0.0
        } else {
            1.0
        };
        let mut out = Vec::with_capacity(entries.len());
        for (_, _, ent, d) in entries {
            let wt = &ent.world_transform;
            let model = Mat4::from_scale_rotation_translation(
                Vec3::from_array(wt.scale),
                Quat::from_xyzw(
                    wt.rotation[0],
                    wt.rotation[1],
                    wt.rotation[2],
                    wt.rotation[3],
                )
                .normalize(),
                Vec3::from_array(wt.position),
            );
            let inv_model = model.inverse();
            let tex_key = d.texture.as_deref().and_then(|raw| {
                let rel = world
                    .scene
                    .assets
                    .get(raw)
                    .map(|a| a.path.as_str())
                    .unwrap_or(raw);
                let k = self.texture_typed_key(rel, true).to_cache_id();
                self.textures.contains_key(&k).then_some(k)
            });
            let (use_tex, albedo_view) = match tex_key.as_deref() {
                Some(k) => (1.0, &self.textures[k].view),
                None => (0.0, &self.textures["__white"].view),
            };
            let color = parse_hex_color_linear(&d.color);
            out.push(DecalDrawItem {
                uniform: GpuDecalUniform {
                    view_proj: vp_cols,
                    inv_view_proj: inv_vp_cols,
                    model: model.to_cols_array_2d(),
                    inv_model: inv_model.to_cols_array_2d(),
                    color_opacity: [color[0], color[1], color[2], d.opacity.clamp(0.0, 1.0)],
                    params: [
                        d.normal_angle_fade_deg.clamp(1.0, 180.0).to_radians().cos(),
                        use_tex,
                        d.metallic.unwrap_or(-1.0),
                        d.roughness.unwrap_or(-1.0),
                    ],
                    screen_params: [
                        setup.render_w as f32,
                        setup.render_h as f32,
                        apply_tonemap,
                        0.0,
                    ],
                    sun_dir_intensity: [
                        setup.sun_dir_to_sun.x,
                        setup.sun_dir_to_sun.y,
                        setup.sun_dir_to_sun.z,
                        setup.sun_color_intensity[3],
                    ],
                    sun_color_ambient: [
                        setup.sun_color_intensity[0],
                        setup.sun_color_intensity[1],
                        setup.sun_color_intensity[2],
                        setup.ambient_intensity,
                    ],
                    ambient_color: [
                        setup.ambient_color[0],
                        setup.ambient_color[1],
                        setup.ambient_color[2],
                        0.0,
                    ],
                },
                albedo_view,
                sampler: &self.linear_sampler,
            });
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_frame_color_passes(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        setup: &FrameSetup,
        items: &[DrawItem],
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        out_w: u32,
        out_h: u32,
        prev_view_proj: Mat4,
        defer_postfx: bool,
        pack_dlss_rr: bool,
        compute_dlss_mvec: bool,
    ) {
        let width = setup.render_w;
        let height = setup.render_h;
        let cluster_selections = self.build_cluster_selections(items, setup, height);
        let is_3d = world.scene.meta.space == SceneSpace::ThreeD;
        let gpu_cull_enabled = is_3d && setup.vg_cfg.as_ref().is_none_or(|c| c.gpu_cull);
        let hi_z_enabled = is_3d && setup.vg_cfg.as_ref().is_none_or(|c| c.hi_z_occlusion);
        let frustum_cull = setup.vg_cfg.as_ref().is_none_or(|c| c.frustum_cull);
        let (cull_plan, cull_instances, batch_bases, init_args) =
            self.build_instanced_cull_plan(items, cluster_selections.as_deref(), gpu_cull_enabled);
        let (cluster_inputs, cluster_indirect) = self.build_cluster_indirect_inputs(
            items,
            cluster_selections.as_deref(),
            gpu_cull_enabled,
        );
        let mut batch_stats = RenderBatchStats {
            opaque_items: items
                .iter()
                .filter(|i| !i.is_alpha_2d && !i.is_translucent_3d)
                .count() as u32,
            gpu_cull_active: cull_plan.is_some() || !cluster_inputs.is_empty(),
            hiz_active: hi_z_enabled && self.gpu_cull.hiz_valid,
            probes_active: self.probes.active_count,
            ..RenderBatchStats::default()
        };
        if cull_plan.is_some() {
            let planes = extract_frustum_planes(setup.view_proj);
            self.gpu_cull.encode_instance_cull(
                &self.device,
                &self.queue,
                encoder,
                &self.draws_bgl,
                &self.draws_buf,
                planes,
                prev_view_proj,
                frustum_cull,
                hi_z_enabled,
                &cull_instances,
                &batch_bases,
                &init_args,
            );
        }
        if !cluster_inputs.is_empty() {
            let planes = extract_frustum_planes(setup.view_proj);
            let tan_half_fov = (setup.fov_rad.clamp(0.1, 3.0) * 0.5).tan().max(1e-4);
            let proj_factor = height.max(1) as f32 / (2.0 * tan_half_fov);
            let bias_mul = setup
                .vg_cfg
                .as_ref()
                .map_or(1.0, |c| 2.0_f32.powf(c.lod_bias.clamp(-8.0, 8.0)));
            let threshold = setup
                .vg_cfg
                .as_ref()
                .map_or(1.5, |c| c.error_threshold_px.max(0.0));
            self.gpu_cull.encode_cluster_cull(
                &self.device,
                &self.queue,
                encoder,
                planes,
                prev_view_proj,
                Vec3::from_array(setup.camera_pos),
                proj_factor,
                bias_mul,
                threshold,
                frustum_cull,
                &cluster_inputs,
            );
        }
        let cluster_ind_opt = (!cluster_inputs.is_empty()).then_some(cluster_indirect.as_slice());

        let hd_any_active = setup.deferred_active
            || setup.gi_cfg.is_some()
            || setup.clouds_cfg.is_some()
            || setup.ocean_cfg.is_some();
        let clear = Self::clear_color(world);
        let grade = evaluate_postfx_volumes(world, setup.camera_pos);
        let lut_key = if grade.active {
            self.resolve_lut_key(world, grade.lut_asset.as_deref())
        } else {
            None
        };
        self.last_postfx_grade = grade.clone();
        self.last_lut_key = lut_key.clone();

        if !setup.postfx_active {
            let sdr_target = if grade.active {
                self.grade_2d
                    .ensure_offscreen_target(&self.device, width, height, format)
                    .clone()
            } else {
                color_view.clone()
            };
            self.encode_color_pass(
                encoder,
                &sdr_target,
                None,
                depth_view,
                format,
                clear,
                setup.draw_skybox,
                items,
                cluster_selections.as_deref(),
                cull_plan.as_ref(),
                cluster_ind_opt,
                &mut batch_stats,
            );
            if is_3d {
                self.encode_splat_terrains(
                    encoder,
                    world,
                    setup,
                    &sdr_target,
                    None,
                    depth_view,
                    format,
                );
                self.decal.ensure_forward_pipeline(&self.device, format);
                let decals = self.collect_decal_draws(world, setup, format);
                batch_stats.decals_drawn = decals.len() as u32;
                self.decal.encode_forward(
                    &self.device,
                    &self.queue,
                    encoder,
                    &sdr_target,
                    depth_view,
                    format,
                    &decals,
                );
                if hi_z_enabled {
                    self.gpu_cull.encode_hiz_build(
                        &self.device,
                        encoder,
                        depth_view,
                        width,
                        height,
                    );
                }
            }
            if let Some(fog_u) = self.collect_fog_volumes(world, setup, width, height, false) {
                self.fog_volume.ensure_pipeline(&self.device, format);
                self.fog_volume.encode(
                    &self.device,
                    &self.queue,
                    encoder,
                    &sdr_target,
                    depth_view,
                    format,
                    &fog_u,
                );
            }
            self.encode_gpu_particles(
                encoder,
                world,
                setup,
                &sdr_target,
                depth_view,
                format,
                width,
                height,
            );
            if grade.active {
                let (lut_view, lut_size) = lut_key
                    .as_deref()
                    .and_then(|k| self.lut_cache.get(k))
                    .map(|(_, v, s)| (v, *s))
                    .unwrap_or((&self.default_lut.1, 2));
                self.grade_2d.blit_graded(
                    &self.device,
                    &self.queue,
                    encoder,
                    color_view,
                    format,
                    &grade,
                    lut_view,
                    lut_size,
                );
            }
            self.encode_outlines(
                encoder, world, setup, items, color_view, format, width, height,
            );
            self.last_batch_stats = batch_stats;
            return;
        }

        self.postfx.ensure_targets(&self.device, width, height);
        if setup.upscaler_active || compute_dlss_mvec {
            let pfx_t = self.postfx.targets();
            self.upscaler.ensure_targets(
                &self.device,
                width,
                height,
                out_w,
                out_h,
                &pfx_t.hdr_depth_view,
                pfx_t.generation,
            );
        }
        if !hd_any_active {
            {
                let (hdr_color_view, g_normal_rough_view, hdr_depth_view) = {
                    let targets = self.postfx.targets();
                    (
                        targets.hdr_color_view.clone(),
                        targets.g_normal_rough_view.clone(),
                        targets.hdr_depth_view.clone(),
                    )
                };
                self.encode_color_pass(
                    encoder,
                    &hdr_color_view,
                    Some(&g_normal_rough_view),
                    &hdr_depth_view,
                    HDR_COLOR_FORMAT,
                    clear,
                    setup.draw_skybox,
                    items,
                    cluster_selections.as_deref(),
                    cull_plan.as_ref(),
                    cluster_ind_opt,
                    &mut batch_stats,
                );
                if is_3d {
                    self.encode_splat_terrains(
                        encoder,
                        world,
                        setup,
                        &hdr_color_view,
                        Some(&g_normal_rough_view),
                        &hdr_depth_view,
                        HDR_COLOR_FORMAT,
                    );
                    self.decal
                        .ensure_forward_pipeline(&self.device, HDR_COLOR_FORMAT);
                    let decals = self.collect_decal_draws(world, setup, HDR_COLOR_FORMAT);
                    batch_stats.decals_drawn = decals.len() as u32;
                    self.decal.encode_forward(
                        &self.device,
                        &self.queue,
                        encoder,
                        &hdr_color_view,
                        &hdr_depth_view,
                        HDR_COLOR_FORMAT,
                        &decals,
                    );
                    if hi_z_enabled {
                        self.gpu_cull.encode_hiz_build(
                            &self.device,
                            encoder,
                            &hdr_depth_view,
                            width,
                            height,
                        );
                    }
                }
                if let Some(fog_u) = self.collect_fog_volumes(world, setup, width, height, false) {
                    self.fog_volume
                        .ensure_pipeline(&self.device, HDR_COLOR_FORMAT);
                    self.fog_volume.encode(
                        &self.device,
                        &self.queue,
                        encoder,
                        &hdr_color_view,
                        &hdr_depth_view,
                        HDR_COLOR_FORMAT,
                        &fog_u,
                    );
                }
                self.encode_gpu_particles(
                    encoder,
                    world,
                    setup,
                    &hdr_color_view,
                    &hdr_depth_view,
                    HDR_COLOR_FORMAT,
                    width,
                    height,
                );
            }
            self.last_batch_stats = batch_stats;
            if let Some(ref dxr_cfg) = setup.dxr_cfg
                && self.dxr_supported
            {
                self.encode_dxr_for_frame(
                    encoder,
                    setup,
                    dxr_cfg,
                    items,
                    prev_view_proj,
                    pack_dlss_rr,
                    width,
                    height,
                );
            }
            if compute_dlss_mvec {
                let hist_ok = self.upscaler.has_history();
                self.upscaler.encode_dlss_motion_vectors(
                    &self.queue,
                    encoder,
                    setup.view_proj,
                    prev_view_proj,
                    setup.jitter_ndc,
                    hist_ok,
                );
                self.last_sl_depth_state = D3D12_STATE_NON_PIXEL_SRV;
            }
            if defer_postfx {
                return;
            }
            let (lut_view, lut_size) = lut_key
                .as_deref()
                .and_then(|k| self.lut_cache.get(k))
                .map(|(_, v, s)| (v, *s))
                .unwrap_or((&self.default_lut.1, 2));
            if setup.upscaler_active {
                self.postfx.encode(
                    &self.device,
                    &self.queue,
                    encoder,
                    self.upscaler.input_view(),
                    HDR_COLOR_FORMAT,
                    &setup.postfx_cfg,
                    setup.view_proj,
                    prev_view_proj,
                    setup.camera_pos,
                    false,
                    &grade,
                    lut_view,
                    lut_size,
                );
                self.upscaler.encode_resolve_and_present(
                    &self.device,
                    &self.queue,
                    encoder,
                    color_view,
                    format,
                    setup.view_proj,
                    setup.jitter_ndc,
                    setup.apply_jitter,
                );
            } else {
                self.postfx.encode(
                    &self.device,
                    &self.queue,
                    encoder,
                    color_view,
                    format,
                    &setup.postfx_cfg,
                    setup.view_proj,
                    prev_view_proj,
                    setup.camera_pos,
                    setup.fxaa_enabled,
                    &grade,
                    lut_view,
                    lut_size,
                );
            }
            self.encode_outlines(
                encoder, world, setup, items, color_view, format, width, height,
            );
            return;
        }

        self.prepare_hd_resources(setup, items, width, height);
        let has_alpha_2d = items.iter().any(|i| i.in_camera_frustum && i.is_alpha_2d);
        let skip_voxel_rtgi = self.dxr_supported && setup.dxr_cfg.as_ref().is_some_and(|c| c.gi);
        let run_voxel_rtgi = setup.gi_cfg.is_some() && !skip_voxel_rtgi;

        if setup.deferred_active {
            {
                let pfx_t = self.postfx.targets();
                self.encode_gbuffer_pass(
                    encoder,
                    &pfx_t.g_normal_rough_view,
                    &pfx_t.hdr_depth_view,
                    items,
                    cluster_selections.as_deref(),
                    cull_plan.as_ref(),
                    cluster_ind_opt,
                    &mut batch_stats,
                );
                let has_fwd_custom_shader = items.iter().any(|i| {
                    i.in_camera_frustum
                        && !i.is_alpha_2d
                        && !i.is_translucent_3d
                        && i.custom_shader_key.is_some()
                });
                if is_3d {
                    if !has_fwd_custom_shader {
                        let decals = self.collect_decal_draws(world, setup, HDR_COLOR_FORMAT);
                        batch_stats.decals_drawn = decals.len() as u32;
                        let gbuf = self.deferred.targets();
                        self.decal.encode_deferred(
                            &self.device,
                            &self.queue,
                            encoder,
                            &gbuf.albedo_metal_view,
                            &pfx_t.hdr_depth_view,
                            &decals,
                        );
                    }
                    if hi_z_enabled {
                        self.gpu_cull.encode_hiz_build(
                            &self.device,
                            encoder,
                            &pfx_t.hdr_depth_view,
                            width,
                            height,
                        );
                    }
                }
            }
            self.last_batch_stats = batch_stats;
            if run_voxel_rtgi && let Some(ref gi_cfg) = setup.gi_cfg {
                self.rtgi.encode_raymarch_and_blur(
                    &self.queue,
                    encoder,
                    gi_cfg,
                    setup.view_proj,
                    setup.camera_pos,
                    width,
                    height,
                );
            }
            {
                let pfx_t = self.postfx.targets();
                let group3_bg = &self
                    .group3_cache
                    .as_ref()
                    .expect("prepare_ibl_and_group3 must run before encode_frame_color_passes")
                    .1;
                let (gi_view, gi_gen) = self.rtgi.active_gi_view(run_voxel_rtgi);
                self.deferred.encode_light_pass(
                    &self.device,
                    encoder,
                    &pfx_t.hdr_color_view,
                    clear,
                    pfx_t.generation,
                    &pfx_t.g_normal_rough_view,
                    &pfx_t.hdr_depth_view,
                    gi_view,
                    gi_gen,
                    group3_bg,
                );
            }
            let has_fwd_custom_shader = items.iter().any(|i| {
                i.in_camera_frustum
                    && !i.is_alpha_2d
                    && !i.is_translucent_3d
                    && i.custom_shader_key.is_some()
            });
            let has_fwd_opaque = items.iter().any(|i| {
                i.in_camera_frustum
                    && !i.is_alpha_2d
                    && !i.is_translucent_3d
                    && (i.is_unlit_2d || i.is_lit_2d || i.custom_shader_key.is_some())
            });
            if has_fwd_opaque || setup.draw_skybox || setup.clouds_cfg.is_some() {
                let pfx_t = self.postfx.targets();
                self.encode_forward_subset_pass(
                    encoder,
                    "zulvox-deferred-hybrid-fwd",
                    &pfx_t.hdr_color_view,
                    &pfx_t.g_normal_rough_view,
                    &pfx_t.hdr_depth_view,
                    wgpu::LoadOp::Load,
                    wgpu::LoadOp::Load,
                    wgpu::LoadOp::Load,
                    setup.draw_skybox,
                    setup.clouds_cfg.is_some(),
                    items,
                    |i| {
                        !i.is_alpha_2d
                            && !i.is_translucent_3d
                            && (i.is_unlit_2d || i.is_lit_2d || i.custom_shader_key.is_some())
                    },
                    None,
                );
            }
            if is_3d && has_fwd_custom_shader {
                self.decal
                    .ensure_forward_pipeline(&self.device, HDR_COLOR_FORMAT);
                let drawn = {
                    let decals = self.collect_decal_draws(world, setup, HDR_COLOR_FORMAT);
                    let pfx_t = self.postfx.targets();
                    self.decal.encode_forward(
                        &self.device,
                        &self.queue,
                        encoder,
                        &pfx_t.hdr_color_view,
                        &pfx_t.hdr_depth_view,
                        HDR_COLOR_FORMAT,
                        &decals,
                    );
                    decals.len() as u32
                };
                self.last_batch_stats.decals_drawn = drawn;
            }
        } else {
            {
                let pfx_t = self.postfx.targets();
                self.encode_forward_subset_pass(
                    encoder,
                    "zulvox-hd-forward-opaque",
                    &pfx_t.hdr_color_view,
                    &pfx_t.g_normal_rough_view,
                    &pfx_t.hdr_depth_view,
                    wgpu::LoadOp::Clear(clear),
                    wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: -1.0,
                        a: 0.0,
                    }),
                    wgpu::LoadOp::Clear(1.0),
                    setup.draw_skybox,
                    false,
                    items,
                    |i| !i.is_alpha_2d && !i.is_translucent_3d,
                    cluster_selections.as_deref(),
                );
                if is_3d {
                    self.decal
                        .ensure_forward_pipeline(&self.device, HDR_COLOR_FORMAT);
                    let decals = self.collect_decal_draws(world, setup, HDR_COLOR_FORMAT);
                    batch_stats.decals_drawn = decals.len() as u32;
                    self.decal.encode_forward(
                        &self.device,
                        &self.queue,
                        encoder,
                        &pfx_t.hdr_color_view,
                        &pfx_t.hdr_depth_view,
                        HDR_COLOR_FORMAT,
                        &decals,
                    );
                    if hi_z_enabled {
                        self.gpu_cull.encode_hiz_build(
                            &self.device,
                            encoder,
                            &pfx_t.hdr_depth_view,
                            width,
                            height,
                        );
                    }
                }
            }
            self.last_batch_stats = batch_stats;
            if run_voxel_rtgi && let Some(ref gi_cfg) = setup.gi_cfg {
                self.rtgi.encode_raymarch_and_blur(
                    &self.queue,
                    encoder,
                    gi_cfg,
                    setup.view_proj,
                    setup.camera_pos,
                    width,
                    height,
                );
                let pfx_t = self.postfx.targets();
                self.rtgi.encode_gi_apply(encoder, &pfx_t.hdr_color_view);
            }
            if setup.clouds_cfg.is_some() {
                let pfx_t = self.postfx.targets();
                self.encode_forward_subset_pass(
                    encoder,
                    "zulvox-hd-clouds-pass",
                    &pfx_t.hdr_color_view,
                    &pfx_t.g_normal_rough_view,
                    &pfx_t.hdr_depth_view,
                    wgpu::LoadOp::Load,
                    wgpu::LoadOp::Load,
                    wgpu::LoadOp::Load,
                    false,
                    true,
                    items,
                    |_| false,
                    None,
                );
            }
        }

        if let Some(ref dxr_cfg) = setup.dxr_cfg
            && self.dxr_supported
        {
            self.encode_dxr_for_frame(
                encoder,
                setup,
                dxr_cfg,
                items,
                prev_view_proj,
                pack_dlss_rr,
                width,
                height,
            );
        }

        if setup.ocean_cfg.is_some() {
            let pfx_t = self.postfx.targets();
            let group3_bg = &self
                .group3_cache
                .as_ref()
                .expect("prepare_ibl_and_group3 must run before encode_frame_color_passes")
                .1;
            self.ocean
                .copy_scene_and_depth(encoder, &pfx_t.hdr_color, &pfx_t.hdr_depth);
            self.ocean.encode_pass(
                encoder,
                &pfx_t.hdr_color_view,
                &pfx_t.g_normal_rough_view,
                &pfx_t.hdr_depth_view,
                group3_bg,
            );
        }

        if items
            .iter()
            .any(|i| i.in_camera_frustum && i.is_translucent_3d)
        {
            let pipes = &self.color_pipelines[&HDR_COLOR_FORMAT];
            let glass_supported = pipes.glass.is_some() && pipes.glass_ds.is_some();
            let has_trans = items.iter().any(|i| {
                i.in_camera_frustum
                    && i.is_translucent_3d
                    && !(glass_supported && i.transmission > 0.01)
            });
            let has_glass = glass_supported
                && items
                    .iter()
                    .any(|i| i.in_camera_frustum && i.is_translucent_3d && i.transmission > 0.01);

            if has_trans {
                let pfx_t = self.postfx.targets();
                let group3_bg = &self
                    .group3_cache
                    .as_ref()
                    .expect("prepare_ibl_and_group3 must run before translucent pass")
                    .1;
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("zulvox-hd-trans-pass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &pfx_t.hdr_color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &pfx_t.g_normal_rough_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &pfx_t.hdr_depth_view,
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
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, &self.draws_bg, &[]);
                pass.set_bind_group(3, group3_bg, &[]);
                #[derive(PartialEq, Eq)]
                enum ActiveTransPipe<'a> {
                    Trans,
                    TransDs,
                    CustomBlend(&'a str),
                }
                let mut active_pipe: Option<ActiveTransPipe<'_>> = None;
                for (idx, item) in items.iter().enumerate() {
                    if !item.in_camera_frustum
                        || !item.is_translucent_3d
                        || (glass_supported && item.transmission > 0.01)
                    {
                        continue;
                    }
                    let desired = if let Some(ref sk) = item.custom_shader_key
                        && self
                            .custom_blend_pipelines
                            .get(&(sk.clone(), HDR_COLOR_FORMAT))
                            .is_some_and(Option::is_some)
                    {
                        ActiveTransPipe::CustomBlend(sk.as_str())
                    } else if item.double_sided {
                        ActiveTransPipe::TransDs
                    } else {
                        ActiveTransPipe::Trans
                    };
                    if active_pipe.as_ref() != Some(&desired) {
                        match desired {
                            ActiveTransPipe::Trans => pass.set_pipeline(&pipes.trans),
                            ActiveTransPipe::TransDs => pass.set_pipeline(&pipes.trans_ds),
                            ActiveTransPipe::CustomBlend(sk) => {
                                let cp = self
                                    .custom_blend_pipelines
                                    .get(&(sk.to_string(), HDR_COLOR_FORMAT))
                                    .and_then(Option::as_ref)
                                    .expect("checked custom blend pipeline presence");
                                pass.set_pipeline(cp);
                            }
                        }
                        active_pipe = Some(desired);
                    }
                    let mat_bg = &self.material_bgs[&item.material_key];
                    pass.set_bind_group(2, mat_bg, &[]);
                    match &item.buffer {
                        DrawBuffer::Static(mk) => {
                            let gm = &self.meshes[mk];
                            pass.set_vertex_buffer(0, gm.vb.slice(..));
                            pass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(0..gm.index_count, 0, idx as u32..(idx as u32 + 1));
                        }
                        DrawBuffer::Skinned {
                            entity_id,
                            first_index,
                            index_count,
                        } => {
                            let gs = &self.skinned_meshes[entity_id];
                            pass.set_vertex_buffer(0, gs.vb.slice(..));
                            pass.set_index_buffer(gs.ib.slice(..), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(
                                *first_index..(*first_index + *index_count),
                                0,
                                idx as u32..(idx as u32 + 1),
                            );
                        }
                        DrawBuffer::Vfx => {}
                    }
                }
            }

            if has_glass {
                let src_hdr = self.postfx.targets().hdr_color.clone();
                let glass_bg = self.ensure_glass_scene_copy(encoder, &src_hdr, width, height);
                let pfx_t = self.postfx.targets();
                let pipes = &self.color_pipelines[&HDR_COLOR_FORMAT];
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("zulvox-hd-glass-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &pfx_t.hdr_color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &pfx_t.hdr_depth_view,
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
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, &self.draws_bg, &[]);
                pass.set_bind_group(3, &glass_bg, &[]);
                let mut active_ds: Option<bool> = None;
                for (idx, item) in items.iter().enumerate() {
                    if !item.in_camera_frustum
                        || !item.is_translucent_3d
                        || item.transmission <= 0.01
                    {
                        continue;
                    }
                    if active_ds != Some(item.double_sided) {
                        let gpipe = if item.double_sided {
                            pipes.glass_ds.as_ref().expect("glass_ds")
                        } else {
                            pipes.glass.as_ref().expect("glass")
                        };
                        pass.set_pipeline(gpipe);
                        active_ds = Some(item.double_sided);
                    }
                    let mat_bg = &self.material_bgs[&item.material_key];
                    pass.set_bind_group(2, mat_bg, &[]);
                    match &item.buffer {
                        DrawBuffer::Static(mk) => {
                            let gm = &self.meshes[mk];
                            pass.set_vertex_buffer(0, gm.vb.slice(..));
                            pass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(0..gm.index_count, 0, idx as u32..(idx as u32 + 1));
                        }
                        DrawBuffer::Skinned {
                            entity_id,
                            first_index,
                            index_count,
                        } => {
                            let gs = &self.skinned_meshes[entity_id];
                            pass.set_vertex_buffer(0, gs.vb.slice(..));
                            pass.set_index_buffer(gs.ib.slice(..), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(
                                *first_index..(*first_index + *index_count),
                                0,
                                idx as u32..(idx as u32 + 1),
                            );
                        }
                        DrawBuffer::Vfx => {}
                    }
                }
            }
        }

        if has_alpha_2d {
            let pfx_t = self.postfx.targets();
            self.encode_forward_subset_pass(
                encoder,
                "zulvox-hd-alpha-pass",
                &pfx_t.hdr_color_view,
                &pfx_t.g_normal_rough_view,
                &pfx_t.hdr_depth_view,
                wgpu::LoadOp::Load,
                wgpu::LoadOp::Load,
                wgpu::LoadOp::Load,
                false,
                false,
                items,
                |i| i.is_alpha_2d,
                None,
            );
        }
        {
            let (hdr_color_view, g_normal_rough_view, hdr_depth_view) = {
                let pfx_t = self.postfx.targets();
                (
                    pfx_t.hdr_color_view.clone(),
                    pfx_t.g_normal_rough_view.clone(),
                    pfx_t.hdr_depth_view.clone(),
                )
            };
            if is_3d {
                self.encode_splat_terrains(
                    encoder,
                    world,
                    setup,
                    &hdr_color_view,
                    Some(&g_normal_rough_view),
                    &hdr_depth_view,
                    HDR_COLOR_FORMAT,
                );
            }
            if let Some(fog_u) = self.collect_fog_volumes(world, setup, width, height, false) {
                self.fog_volume
                    .ensure_pipeline(&self.device, HDR_COLOR_FORMAT);
                self.fog_volume.encode(
                    &self.device,
                    &self.queue,
                    encoder,
                    &hdr_color_view,
                    &hdr_depth_view,
                    HDR_COLOR_FORMAT,
                    &fog_u,
                );
            }
            self.encode_gpu_particles(
                encoder,
                world,
                setup,
                &hdr_color_view,
                &hdr_depth_view,
                HDR_COLOR_FORMAT,
                width,
                height,
            );
        }

        if compute_dlss_mvec {
            let hist_ok = self.upscaler.has_history();
            self.upscaler.encode_dlss_motion_vectors(
                &self.queue,
                encoder,
                setup.view_proj,
                prev_view_proj,
                setup.jitter_ndc,
                hist_ok,
            );
            self.last_sl_depth_state = D3D12_STATE_NON_PIXEL_SRV;
        }
        if defer_postfx {
            return;
        }

        let (lut_view, lut_size) = lut_key
            .as_deref()
            .and_then(|k| self.lut_cache.get(k))
            .map(|(_, v, s)| (v, *s))
            .unwrap_or((&self.default_lut.1, 2));
        if setup.upscaler_active {
            self.postfx.encode(
                &self.device,
                &self.queue,
                encoder,
                self.upscaler.input_view(),
                HDR_COLOR_FORMAT,
                &setup.postfx_cfg,
                setup.view_proj,
                prev_view_proj,
                setup.camera_pos,
                false,
                &grade,
                lut_view,
                lut_size,
            );
            self.upscaler.encode_resolve_and_present(
                &self.device,
                &self.queue,
                encoder,
                color_view,
                format,
                setup.view_proj,
                setup.jitter_ndc,
                setup.apply_jitter,
            );
        } else {
            self.postfx.encode(
                &self.device,
                &self.queue,
                encoder,
                color_view,
                format,
                &setup.postfx_cfg,
                setup.view_proj,
                prev_view_proj,
                setup.camera_pos,
                setup.fxaa_enabled,
                &grade,
                lut_view,
                lut_size,
            );
        }
        self.encode_outlines(
            encoder, world, setup, items, color_view, format, width, height,
        );
    }

    fn ensure_dlss_out_initialized(&self, encoder: &mut wgpu::CommandEncoder) {
        if !self.upscaler.dlss_out_was_sampled()
            && let Some(out_view) = self.upscaler.dlss_out_view()
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zulvox-dlss-out-init-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out_view,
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
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_eval_native_dlss(
        &mut self,
        setup: &FrameSetup,
        prev_view_proj: Mat4,
        out_w: u32,
        out_h: u32,
        want_rr: bool,
        want_sr: bool,
    ) -> bool {
        let Some(ref gfx) = self.graphics_override else {
            self.streamline.set_dlss_sr_active(false);
            self.streamline.set_dlss_rr_active(false);
            return false;
        };
        let frame_id = self.external_frame_id.unwrap_or(self.frame_counter);
        let mode = Self::dlss_mode_for_quality(gfx.upscaler_quality);
        let reset = !self.upscaler.has_history();
        let cam_params = self.build_sl_cam_params(setup, prev_view_proj, reset);
        self.last_sl_cam = Some(cam_params);
        let state_before = if self.upscaler.dlss_out_was_sampled() {
            D3D12_STATE_COPY_SOURCE
        } else {
            D3D12_STATE_RENDER_TARGET
        };
        let state_after = state_before;

        if want_rr
            && let (Some(guides), Some(color_out)) =
                (self.dxr.dlss_rr_guides(), self.upscaler.dlss_out_tex())
        {
            let inputs = SlDlssRrInputs {
                frame_id,
                mode,
                render_w: setup.render_w,
                render_h: setup.render_h,
                out_w,
                out_h,
                sharpness: 0.0,
                color_in: guides.color,
                color_out,
                color_out_state_before: state_before,
                color_out_state_after: state_after,
                diff_albedo: guides.diff_albedo,
                spec_albedo: guides.spec_albedo,
                normal_roughness: guides.normal_roughness,
                linear_depth: guides.linear_depth,
                spec_hit_distance: guides.spec_hit_distance,
                mvec: guides.motion_vectors,
                cam: cam_params,
            };
            if self
                .streamline
                .evaluate_dlss_rr(&self.device, &self.queue, &inputs)
            {
                self.streamline.set_dlss_sr_active(false);
                return true;
            }
        } else {
            self.streamline.set_dlss_rr_active(false);
        }

        if want_sr
            && let (Some(mvec), Some(color_out)) =
                (self.upscaler.dlss_mvec_tex(), self.upscaler.dlss_out_tex())
        {
            let pfx_t = self.postfx.targets();
            let inputs = SlDlssSrInputs {
                frame_id,
                mode,
                render_w: setup.render_w,
                render_h: setup.render_h,
                out_w,
                out_h,
                sharpness: 0.0,
                color_in: &pfx_t.hdr_color,
                color_in_state: D3D12_STATE_RENDER_TARGET,
                color_out,
                color_out_state_before: state_before,
                color_out_state_after: state_after,
                depth: &pfx_t.hdr_depth,
                depth_state: D3D12_STATE_NON_PIXEL_SRV,
                mvec,
                mvec_state: crate::streamline::D3D12_STATE_UAV,
                cam: cam_params,
            };
            if self
                .streamline
                .evaluate_dlss_sr(&self.device, &self.queue, &inputs)
            {
                return true;
            }
        } else {
            self.streamline.set_dlss_sr_active(false);
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_post_dlss_or_fallback(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        setup: &FrameSetup,
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        out_w: u32,
        out_h: u32,
        prev_view_proj: Mat4,
        dlss_ok: bool,
    ) {
        if dlss_ok && let Some(dlss_out) = self.upscaler.dlss_out_tex() {
            self.dlss_postfx.ensure_targets(&self.device, out_w, out_h);
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: dlss_out,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.dlss_postfx.targets().hdr_color,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: out_w,
                    height: out_h,
                    depth_or_array_layers: 1,
                },
            );
            let mut full_cfg = setup.postfx_cfg.clone();
            full_cfg.ssao = None;
            full_cfg.ssr = None;
            full_cfg.dof = None;
            full_cfg.motion_blur = None;
            let (lut_view, lut_size) = self
                .last_lut_key
                .as_deref()
                .and_then(|k| self.lut_cache.get(k))
                .map(|(_, v, s)| (v, *s))
                .unwrap_or((&self.default_lut.1, 2));
            self.dlss_postfx.encode(
                &self.device,
                &self.queue,
                encoder,
                color_view,
                format,
                &full_cfg,
                setup.view_proj,
                prev_view_proj,
                setup.camera_pos,
                false,
                &self.last_postfx_grade,
                lut_view,
                lut_size,
            );
            self.upscaler.mark_dlss_out_sampled();
            self.upscaler.mark_dlss_frame_done(setup.view_proj);
            return;
        }
        let (lut_view, lut_size) = self
            .last_lut_key
            .as_deref()
            .and_then(|k| self.lut_cache.get(k))
            .map(|(_, v, s)| (v, *s))
            .unwrap_or((&self.default_lut.1, 2));
        if setup.upscaler_active {
            self.postfx.encode(
                &self.device,
                &self.queue,
                encoder,
                self.upscaler.input_view(),
                HDR_COLOR_FORMAT,
                &setup.postfx_cfg,
                setup.view_proj,
                prev_view_proj,
                setup.camera_pos,
                false,
                &self.last_postfx_grade,
                lut_view,
                lut_size,
            );
            self.upscaler.encode_resolve_and_present(
                &self.device,
                &self.queue,
                encoder,
                color_view,
                format,
                setup.view_proj,
                setup.jitter_ndc,
                setup.apply_jitter,
            );
        } else {
            self.postfx.encode(
                &self.device,
                &self.queue,
                encoder,
                color_view,
                format,
                &setup.postfx_cfg,
                setup.view_proj,
                prev_view_proj,
                setup.camera_pos,
                setup.fxaa_enabled,
                &self.last_postfx_grade,
                lut_view,
                lut_size,
            );
        }
    }

    fn encode_id_depth_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        id_view: &wgpu::TextureView,
        depth_m_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        items: &[DrawItem],
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-id-depth-pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: id_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: depth_m_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: -1.0,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.id_depth_pipeline);
        pass.set_bind_group(0, &self.frame_bg, &[]);
        pass.set_bind_group(1, &self.draws_bg, &[]);
        for (idx, item) in items.iter().enumerate() {
            if !item.in_camera_frustum {
                continue;
            }
            let (vb, ib, first_index, index_count) = match &item.buffer {
                DrawBuffer::Static(mesh_key) => {
                    let gpu_m = &self.meshes[mesh_key];
                    (&gpu_m.vb, &gpu_m.ib, 0, gpu_m.index_count)
                }
                DrawBuffer::Skinned {
                    entity_id: eid,
                    first_index,
                    index_count,
                } => {
                    let gpu_sk = &self.skinned_meshes[eid];
                    (&gpu_sk.vb, &gpu_sk.ib, *first_index, *index_count)
                }
                // Particles carry entity_id = 0 and use alpha blending; skip them in ID+Depth
                // so they never overwrite picking IDs or linear depth of geometry behind them.
                DrawBuffer::Vfx => continue,
            };
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(
                first_index..(first_index + index_count),
                0,
                idx as u32..(idx as u32 + 1),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_surface(
        &mut self,
        world: &World,
        surface_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        alpha: f32,
    ) {
        self.render_to_view_with_camera(
            world,
            surface_view,
            depth_view,
            format,
            width,
            height,
            alpha,
            None,
        );
    }

    fn encode_shadow_for_items(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        setup: &FrameSetup,
        items: &[DrawItem],
    ) {
        self.shadow_resources
            .upload_uniforms(&self.queue, &setup.shadow_uniforms);
        if setup.shadow_active {
            self.shadow_resources
                .ensure_resolution(&self.device, setup.shadow_cfg.resolution);
            let meshes = &self.meshes;
            let skinned_meshes = &self.skinned_meshes;
            let casters: Vec<ShadowDraw<'_>> = items
                .iter()
                .enumerate()
                .filter_map(|(idx, item)| {
                    if !item.cast_shadow || item.is_alpha_2d {
                        return None;
                    }
                    let (vb, ib, first_index, index_count) = match &item.buffer {
                        DrawBuffer::Static(mesh_key) => {
                            let gm = meshes.get(mesh_key)?;
                            (&gm.vb, &gm.ib, 0, gm.index_count)
                        }
                        DrawBuffer::Skinned {
                            entity_id: eid,
                            first_index,
                            index_count,
                        } => {
                            let gs = skinned_meshes.get(eid)?;
                            (&gs.vb, &gs.ib, *first_index, *index_count)
                        }
                        DrawBuffer::Vfx => return None,
                    };
                    Some(ShadowDraw {
                        draw_idx: idx as u32,
                        vb,
                        ib,
                        first_index,
                        index_count,
                        world_aabb: item.world_aabb,
                    })
                })
                .collect();
            self.shadow_resources.encode_shadow_passes(
                &self.queue,
                encoder,
                &self.draws_bg,
                &setup.shadow_slices,
                &setup.shadow_active_layers,
                &casters,
            );
        } else {
            self.shadow_resources.ensure_initialized(encoder);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_view_with_camera(
        &mut self,
        world: &World,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        alpha: f32,
        override_cam: Option<&CameraOverride>,
    ) {
        self.last_scene_dxr_mode = world
            .scene
            .meta
            .environment
            .as_ref()
            .and_then(|e| e.dxr.as_ref())
            .filter(|c| c.enabled)
            .map(|c| c.mode);
        if override_cam.is_none()
            && let Some(split_cfg) = self.effective_splitscreen(world, None)
        {
            let vps = self.render_splitscreen_tiles(
                world, color_view, format, width, height, alpha, &split_cfg,
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("zulvox-split-ui-encoder"),
                });
            let suppress_scene_ui = self
                .overlay_doc
                .as_ref()
                .is_some_and(|d| self.overlay_is_modal || d.id == "gfx-overlay-modal");
            if !suppress_scene_ui {
                self.ui_pass.encode_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    color_view,
                    format,
                    width,
                    height,
                    self.ui_scale,
                    world,
                    self.hovered_ui.as_deref(),
                    self.pressed_ui.as_deref(),
                );
            }
            if split_cfg.show_player_badges && !suppress_scene_ui {
                let badges = build_player_badges_doc(&vps, width, height);
                let empty_map = BTreeMap::new();
                self.ui_pass.encode_document_slot_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    color_view,
                    format,
                    width,
                    height,
                    1.0,
                    &badges,
                    &empty_map,
                    &empty_map,
                    None,
                    None,
                    2,
                );
            }
            if let Some(ref overlay_doc) = self.overlay_doc {
                let empty_map = BTreeMap::new();
                self.ui_pass.encode_document_slot_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    color_view,
                    format,
                    width,
                    height,
                    self.ui_scale,
                    overlay_doc,
                    &empty_map,
                    &empty_map,
                    self.overlay_hovered.as_deref(),
                    self.overlay_pressed.as_deref(),
                    1,
                );
            }
            self.queue.submit(std::iter::once(encoder.finish()));
            self.frame_counter = self.frame_counter.wrapping_add(1);
            return;
        }
        self.last_output_dims = (width.max(1), height.max(1));
        let (render_w, render_h, upscaler_active, apply_jitter) =
            self.resolve_render_dims(Some(world), None, width, height);
        let mut cam = resolve_camera(world, render_w, render_h, alpha, override_cam);
        let unjittered_vp = cam.view_proj;
        let jitter_ndc = self.apply_jitter_to_cam(&mut cam, render_w, render_h, apply_jitter);
        let setup = self.build_frame_setup(
            world,
            &cam,
            unjittered_vp,
            render_w,
            render_h,
            upscaler_active,
            apply_jitter,
            jitter_ndc,
        );
        self.queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&setup.uniforms));

        let color_format = if setup.postfx_active {
            HDR_COLOR_FORMAT
        } else {
            format
        };
        self.ensure_color_pipelines(color_format);

        let (items, _) = self.prepare_draws(
            world,
            alpha,
            &cam,
            height,
            crate::graphics_ui::compute_effective_ui_scale(
                height,
                self.ui_scale as f64,
                &world.ui_config,
                world.ui_scale_override,
            ),
        );
        self.ensure_custom_pipelines(&items, color_format);
        if !items.is_empty() {
            self.ensure_draws_capacity(items.len());
            let uniforms: Vec<DrawUniform> = items.iter().map(|i| i.uniform).collect();
            self.queue
                .write_buffer(&self.draws_buf, 0, bytemuck::cast_slice(&uniforms));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("zulvox-surface-encoder"),
            });
        let prev_view_proj =
            self.resolve_prev_view_proj(world, render_w, render_h, override_cam, setup.view_proj);
        let req_dlss = self
            .graphics_override
            .as_ref()
            .is_some_and(|g| g.upscaler == UpscalerMode::Dlss);
        let is_pt = self.dxr_supported
            && setup
                .dxr_cfg
                .as_ref()
                .is_some_and(|c| c.mode == RayTracingMode::PathTracing);
        let supersampled = setup.render_w > width || setup.render_h > height;
        let want_rr = setup.postfx_active
            && req_dlss
            && is_pt
            && !supersampled
            && self.streamline.status().dlss_rr_supported;
        let want_sr = setup.postfx_active
            && req_dlss
            && !want_rr
            && !supersampled
            && self.streamline.status().dlss_sr_supported;
        let try_dlss = want_rr || want_sr;
        let compute_mvec = setup.postfx_active && (want_sr || self.mvec_for_fg);

        self.encode_shadow_for_items(&mut encoder, &setup, &items);
        self.prepare_ibl_and_group3(world, &setup, color_format);
        let needs_resample_blit =
            !setup.upscaler_active && (setup.render_w != width || setup.render_h != height);
        if needs_resample_blit {
            let (res_color, res_depth) = self.resample_blit.ensure_targets(
                &self.device,
                setup.render_w,
                setup.render_h,
                format,
            );
            self.encode_frame_color_passes(
                &mut encoder,
                world,
                &setup,
                &items,
                &res_color,
                &res_depth,
                format,
                setup.render_w,
                setup.render_h,
                prev_view_proj,
                false,
                false,
                compute_mvec,
            );
            self.resample_blit
                .encode_blit(&self.device, &mut encoder, color_view, format);
        } else {
            self.encode_frame_color_passes(
                &mut encoder,
                world,
                &setup,
                &items,
                color_view,
                depth_view,
                format,
                width,
                height,
                prev_view_proj,
                try_dlss,
                want_rr,
                compute_mvec,
            );
        }
        if try_dlss {
            self.ensure_dlss_out_initialized(&mut encoder);
            self.queue.submit(std::iter::once(encoder.finish()));
            let dlss_ok =
                self.try_eval_native_dlss(&setup, prev_view_proj, width, height, want_rr, want_sr);
            let mut post_enc =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("zulvox-surface-post-dlss"),
                    });
            self.encode_post_dlss_or_fallback(
                &mut post_enc,
                &setup,
                color_view,
                format,
                width,
                height,
                prev_view_proj,
                dlss_ok,
            );
            encoder = post_enc;
        } else {
            self.streamline.set_dlss_sr_active(false);
            self.streamline.set_dlss_rr_active(false);
            self.last_sl_cam = Some(self.build_sl_cam_params(
                &setup,
                prev_view_proj,
                !self.upscaler.has_history(),
            ));
        }
        let suppress_scene_ui = self
            .overlay_doc
            .as_ref()
            .is_some_and(|d| self.overlay_is_modal || d.id == "gfx-overlay-modal");
        if !suppress_scene_ui {
            self.ui_pass.encode_scaled(
                &self.device,
                &self.queue,
                &mut encoder,
                color_view,
                format,
                width,
                height,
                self.ui_scale,
                world,
                self.hovered_ui.as_deref(),
                self.pressed_ui.as_deref(),
            );
        }
        if let Some(ref overlay_doc) = self.overlay_doc {
            let empty_map = BTreeMap::new();
            self.ui_pass.encode_document_slot_scaled(
                &self.device,
                &self.queue,
                &mut encoder,
                color_view,
                format,
                width,
                height,
                self.ui_scale,
                overlay_doc,
                &empty_map,
                &empty_map,
                self.overlay_hovered.as_deref(),
                self.overlay_pressed.as_deref(),
                1,
            );
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        self.prev_view_proj = Some(setup.view_proj);
        self.frame_counter = self.frame_counter.wrapping_add(1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_hudless_and_final(
        &mut self,
        world: &World,
        final_tex: &wgpu::Texture,
        final_view: &wgpu::TextureView,
        hudless_tex: &wgpu::Texture,
        depth_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        alpha: f32,
    ) -> u32 {
        self.last_scene_dxr_mode = world
            .scene
            .meta
            .environment
            .as_ref()
            .and_then(|e| e.dxr.as_ref())
            .filter(|c| c.enabled)
            .map(|c| c.mode);
        if let Some(split_cfg) = self.effective_splitscreen(world, None) {
            let vps = self.render_splitscreen_tiles(
                world, final_view, format, width, height, alpha, &split_cfg,
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("zulvox-sl-split-ui-encoder"),
                });
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: final_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: hudless_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            let suppress_scene_ui = self
                .overlay_doc
                .as_ref()
                .is_some_and(|d| self.overlay_is_modal || d.id == "gfx-overlay-modal");
            let mut final_drawn_ui = if suppress_scene_ui {
                false
            } else {
                self.ui_pass.encode_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    final_view,
                    format,
                    width,
                    height,
                    self.ui_scale,
                    world,
                    self.hovered_ui.as_deref(),
                    self.pressed_ui.as_deref(),
                )
            };
            if split_cfg.show_player_badges && !suppress_scene_ui {
                let badges = build_player_badges_doc(&vps, width, height);
                let empty_map = BTreeMap::new();
                final_drawn_ui |= self.ui_pass.encode_document_slot_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    final_view,
                    format,
                    width,
                    height,
                    1.0,
                    &badges,
                    &empty_map,
                    &empty_map,
                    None,
                    None,
                    2,
                );
            }
            if let Some(ref overlay_doc) = self.overlay_doc {
                let empty_map = BTreeMap::new();
                final_drawn_ui |= self.ui_pass.encode_document_slot_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    final_view,
                    format,
                    width,
                    height,
                    self.ui_scale,
                    overlay_doc,
                    &empty_map,
                    &empty_map,
                    self.overlay_hovered.as_deref(),
                    self.overlay_pressed.as_deref(),
                    1,
                );
            }
            self.queue.submit(std::iter::once(encoder.finish()));
            self.frame_counter = self.frame_counter.wrapping_add(1);
            return if final_drawn_ui {
                D3D12_STATE_RENDER_TARGET
            } else {
                D3D12_STATE_COPY_SOURCE
            };
        }
        self.last_output_dims = (width.max(1), height.max(1));
        let (render_w, render_h, upscaler_active, apply_jitter) =
            self.resolve_render_dims(Some(world), None, width, height);
        let mut cam = resolve_camera(world, render_w, render_h, alpha, None);
        let unjittered_vp = cam.view_proj;
        let jitter_ndc = self.apply_jitter_to_cam(&mut cam, render_w, render_h, apply_jitter);
        let setup = self.build_frame_setup(
            world,
            &cam,
            unjittered_vp,
            render_w,
            render_h,
            upscaler_active,
            apply_jitter,
            jitter_ndc,
        );
        self.queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&setup.uniforms));
        let color_format = if setup.postfx_active {
            HDR_COLOR_FORMAT
        } else {
            format
        };
        self.ensure_color_pipelines(color_format);
        let (items, _) = self.prepare_draws(
            world,
            alpha,
            &cam,
            height,
            crate::graphics_ui::compute_effective_ui_scale(
                height,
                self.ui_scale as f64,
                &world.ui_config,
                world.ui_scale_override,
            ),
        );
        self.ensure_custom_pipelines(&items, color_format);
        if !items.is_empty() {
            self.ensure_draws_capacity(items.len());
            let uniforms: Vec<DrawUniform> = items.iter().map(|i| i.uniform).collect();
            self.queue
                .write_buffer(&self.draws_buf, 0, bytemuck::cast_slice(&uniforms));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("zulvox-sl-swapchain-encoder"),
            });
        let prev_view_proj =
            self.resolve_prev_view_proj(world, render_w, render_h, None, setup.view_proj);
        let req_dlss = self
            .graphics_override
            .as_ref()
            .is_some_and(|g| g.upscaler == UpscalerMode::Dlss);
        let is_pt = self.dxr_supported
            && setup
                .dxr_cfg
                .as_ref()
                .is_some_and(|c| c.mode == RayTracingMode::PathTracing);
        let supersampled = setup.render_w > width || setup.render_h > height;
        let want_rr = setup.postfx_active
            && req_dlss
            && is_pt
            && !supersampled
            && self.streamline.status().dlss_rr_supported;
        let want_sr = setup.postfx_active
            && req_dlss
            && !want_rr
            && !supersampled
            && self.streamline.status().dlss_sr_supported;
        let try_dlss = want_rr || want_sr;
        let compute_mvec = setup.postfx_active && (want_sr || self.mvec_for_fg);

        self.encode_shadow_for_items(&mut encoder, &setup, &items);
        self.prepare_ibl_and_group3(world, &setup, color_format);
        let needs_resample_blit =
            !setup.upscaler_active && (setup.render_w != width || setup.render_h != height);
        if needs_resample_blit {
            let (res_color, res_depth) = self.resample_blit.ensure_targets(
                &self.device,
                setup.render_w,
                setup.render_h,
                format,
            );
            self.encode_frame_color_passes(
                &mut encoder,
                world,
                &setup,
                &items,
                &res_color,
                &res_depth,
                format,
                setup.render_w,
                setup.render_h,
                prev_view_proj,
                false,
                false,
                compute_mvec,
            );
            self.resample_blit
                .encode_blit(&self.device, &mut encoder, final_view, format);
        } else {
            self.encode_frame_color_passes(
                &mut encoder,
                world,
                &setup,
                &items,
                final_view,
                depth_view,
                format,
                width,
                height,
                prev_view_proj,
                try_dlss,
                want_rr,
                compute_mvec,
            );
        }
        if try_dlss {
            self.ensure_dlss_out_initialized(&mut encoder);
            self.queue.submit(std::iter::once(encoder.finish()));
            let dlss_ok =
                self.try_eval_native_dlss(&setup, prev_view_proj, width, height, want_rr, want_sr);
            let mut post_enc =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("zulvox-sl-post-dlss"),
                    });
            self.encode_post_dlss_or_fallback(
                &mut post_enc,
                &setup,
                final_view,
                format,
                width,
                height,
                prev_view_proj,
                dlss_ok,
            );
            encoder = post_enc;
        } else {
            self.streamline.set_dlss_sr_active(false);
            self.streamline.set_dlss_rr_active(false);
            self.last_sl_cam = Some(self.build_sl_cam_params(
                &setup,
                prev_view_proj,
                !self.upscaler.has_history(),
            ));
        }
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: final_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: hudless_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let suppress_scene_ui = self
            .overlay_doc
            .as_ref()
            .is_some_and(|d| self.overlay_is_modal || d.id == "gfx-overlay-modal");
        let mut final_drawn_ui = if suppress_scene_ui {
            false
        } else {
            self.ui_pass.encode_scaled(
                &self.device,
                &self.queue,
                &mut encoder,
                final_view,
                format,
                width,
                height,
                self.ui_scale,
                world,
                self.hovered_ui.as_deref(),
                self.pressed_ui.as_deref(),
            )
        };
        if let Some(ref overlay_doc) = self.overlay_doc {
            let empty_map = BTreeMap::new();
            final_drawn_ui |= self.ui_pass.encode_document_slot_scaled(
                &self.device,
                &self.queue,
                &mut encoder,
                final_view,
                format,
                width,
                height,
                self.ui_scale,
                overlay_doc,
                &empty_map,
                &empty_map,
                self.overlay_hovered.as_deref(),
                self.overlay_pressed.as_deref(),
                1,
            );
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        self.prev_view_proj = Some(setup.view_proj);
        self.frame_counter = self.frame_counter.wrapping_add(1);
        if final_drawn_ui {
            D3D12_STATE_RENDER_TARGET
        } else {
            D3D12_STATE_COPY_SOURCE
        }
    }

    fn create_tex(
        &self,
        label: &str,
        w: u32,
        h: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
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
    }

    fn readback_bytes(
        &self,
        encoder: wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        w: u32,
        h: u32,
        bytes_per_px: u32,
    ) -> Result<Vec<u8>, RenderError> {
        let padded_bpr = align_up(w * bytes_per_px, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RenderError::Map(e.to_string()))?
            .map_err(|e| RenderError::Map(e.to_string()))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| RenderError::Map(e.to_string()))?;
        let unpadded = (w * bytes_per_px) as usize;
        let mut out = Vec::with_capacity(unpadded * h as usize);
        for row in 0..h as usize {
            let start = row * padded_bpr as usize;
            out.extend_from_slice(&data[start..start + unpadded]);
        }
        drop(data);
        buf.unmap();
        Ok(out)
    }

    fn schedule_copy(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
        bytes_per_px: u32,
    ) -> wgpu::Buffer {
        let padded_bpr = align_up(w * bytes_per_px, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zulvox-readback"),
            size: (padded_bpr * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        buf
    }

    pub fn render_png(
        &mut self,
        world: &World,
        req: &RenderFrameRequest,
    ) -> Result<RenderedFrame, RenderError> {
        self.render_png_internal(world, req, 1)
    }

    /// Renders `pt_frames.clamp(1, 64)` progressive frames (e.g., for DXR path tracing + SVGF
    /// temporal convergence) before encoding the final PNG readback.
    pub fn render_png_accumulated(
        &mut self,
        world: &World,
        req: &RenderFrameRequest,
        pt_frames: u32,
    ) -> Result<RenderedFrame, String> {
        self.render_png_internal(world, req, pt_frames.clamp(1, 64))
            .map_err(|e| e.to_string())
    }

    fn render_png_internal(
        &mut self,
        world: &World,
        req: &RenderFrameRequest,
        frame_count: u32,
    ) -> Result<RenderedFrame, RenderError> {
        self.sync_scene_generation(world.scene_generation);
        self.drain_streaming_sync();
        let req_render_res = match (req.render_width, req.render_height) {
            (Some(rw), Some(rh)) => Some((rw, rh)),
            (None, None) => None,
            _ => {
                return Err(RenderError::InvalidRequest(
                    "renderWidth and renderHeight must both be provided together".to_string(),
                ));
            }
        };
        let w = req.width.unwrap_or(640).clamp(16, 4096);
        let h = req.height.unwrap_or(360).clamp(16, 4096);
        self.last_output_dims = (w, h);
        let alpha = req.alpha.unwrap_or(1.0);
        let total_frames = frame_count.clamp(1, 64);
        let frame_ui_scale = if let Some(s) = req.ui_scale
            && s.is_finite()
            && s > 0.0
        {
            s.clamp(0.5, 4.0)
        } else if world.ui_scale_override.is_some()
            || world.ui_config.scale_mode == zulvox_contract::UiScaleMode::ReferenceHeight
        {
            crate::graphics_ui::compute_effective_ui_scale(
                h,
                self.ui_scale as f64,
                &world.ui_config,
                world.ui_scale_override,
            )
        } else {
            self.ui_scale
        };

        let color_tex = self.create_tex(
            "zulvox-offscreen-color",
            w,
            h,
            OFFSCREEN_COLOR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let depth_tex = self.create_tex(
            "zulvox-offscreen-depth",
            w,
            h,
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut final_rgba = Vec::new();
        let split_opt = if req.camera.is_none() {
            self.effective_splitscreen(world, req.split_screen.as_ref())
        } else {
            None
        };
        if let Some(split_cfg) = split_opt {
            self.last_scene_dxr_mode = world
                .scene
                .meta
                .environment
                .as_ref()
                .and_then(|e| e.dxr.as_ref())
                .filter(|c| c.enabled)
                .map(|c| c.mode);
            let vps = self.render_splitscreen_tiles(
                world,
                &color_view,
                OFFSCREEN_COLOR_FORMAT,
                w,
                h,
                alpha,
                &split_cfg,
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("zulvox-offscreen-split-ui"),
                });
            let suppress_scene_ui = self
                .overlay_doc
                .as_ref()
                .is_some_and(|d| self.overlay_is_modal || d.id == "gfx-overlay-modal");
            if !suppress_scene_ui {
                self.ui_pass.encode_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    &color_view,
                    OFFSCREEN_COLOR_FORMAT,
                    w,
                    h,
                    frame_ui_scale,
                    world,
                    self.hovered_ui.as_deref(),
                    self.pressed_ui.as_deref(),
                );
            }
            if split_cfg.show_player_badges && !suppress_scene_ui {
                let badges = build_player_badges_doc(&vps, w, h);
                let empty_map = BTreeMap::new();
                self.ui_pass.encode_document_slot_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    &color_view,
                    OFFSCREEN_COLOR_FORMAT,
                    w,
                    h,
                    1.0,
                    &badges,
                    &empty_map,
                    &empty_map,
                    None,
                    None,
                    2,
                );
            }
            if let Some(ref overlay_doc) = self.overlay_doc {
                let empty_map = BTreeMap::new();
                self.ui_pass.encode_document_slot_scaled(
                    &self.device,
                    &self.queue,
                    &mut encoder,
                    &color_view,
                    OFFSCREEN_COLOR_FORMAT,
                    w,
                    h,
                    frame_ui_scale,
                    overlay_doc,
                    &empty_map,
                    &empty_map,
                    self.overlay_hovered.as_deref(),
                    self.overlay_pressed.as_deref(),
                    1,
                );
            }
            let read_buf = self.schedule_copy(&mut encoder, &color_tex, w, h, 4);
            final_rgba = self.readback_bytes(encoder, &read_buf, w, h, 4)?;
            self.frame_counter = self.frame_counter.wrapping_add(1);
        } else {
            for frame_i in 0..total_frames {
                let is_last = frame_i + 1 == total_frames;
                self.last_scene_dxr_mode = world
                    .scene
                    .meta
                    .environment
                    .as_ref()
                    .and_then(|e| e.dxr.as_ref())
                    .filter(|c| c.enabled)
                    .map(|c| c.mode);
                let (render_w, render_h, upscaler_active, apply_jitter) =
                    self.resolve_render_dims(Some(world), req_render_res, w, h);
                let mut cam = resolve_camera(world, render_w, render_h, alpha, req.camera.as_ref());
                let unjittered_vp = cam.view_proj;
                let jitter_ndc =
                    self.apply_jitter_to_cam(&mut cam, render_w, render_h, apply_jitter);
                let setup = self.build_frame_setup(
                    world,
                    &cam,
                    unjittered_vp,
                    render_w,
                    render_h,
                    upscaler_active,
                    apply_jitter,
                    jitter_ndc,
                );
                self.queue
                    .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&setup.uniforms));

                let color_format = if setup.postfx_active {
                    HDR_COLOR_FORMAT
                } else {
                    OFFSCREEN_COLOR_FORMAT
                };
                self.ensure_color_pipelines(color_format);

                let (items, _) = self.prepare_draws(world, alpha, &cam, h, frame_ui_scale);
                self.ensure_custom_pipelines(&items, color_format);
                if !items.is_empty() {
                    self.ensure_draws_capacity(items.len());
                    let uniforms: Vec<DrawUniform> = items.iter().map(|i| i.uniform).collect();
                    self.queue
                        .write_buffer(&self.draws_buf, 0, bytemuck::cast_slice(&uniforms));
                }

                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("zulvox-offscreen-encoder"),
                        });
                let prev_view_proj = self.resolve_prev_view_proj(
                    world,
                    render_w,
                    render_h,
                    req.camera.as_ref(),
                    setup.view_proj,
                );
                let req_dlss = self
                    .graphics_override
                    .as_ref()
                    .is_some_and(|g| g.upscaler == UpscalerMode::Dlss);
                let is_pt = self.dxr_supported
                    && setup
                        .dxr_cfg
                        .as_ref()
                        .is_some_and(|c| c.mode == RayTracingMode::PathTracing);
                let supersampled = setup.render_w > w || setup.render_h > h;
                let want_rr = setup.postfx_active
                    && req_dlss
                    && is_pt
                    && !supersampled
                    && self.streamline.status().dlss_rr_supported;
                let want_sr = setup.postfx_active
                    && req_dlss
                    && !want_rr
                    && !supersampled
                    && self.streamline.status().dlss_sr_supported;
                let try_dlss = want_rr || want_sr;
                let compute_mvec = setup.postfx_active && (want_sr || self.mvec_for_fg);

                self.encode_shadow_for_items(&mut encoder, &setup, &items);
                self.prepare_ibl_and_group3(world, &setup, color_format);
                let needs_resample_blit =
                    !setup.upscaler_active && (setup.render_w != w || setup.render_h != h);
                if needs_resample_blit {
                    let (res_color, res_depth) = self.resample_blit.ensure_targets(
                        &self.device,
                        setup.render_w,
                        setup.render_h,
                        OFFSCREEN_COLOR_FORMAT,
                    );
                    self.encode_frame_color_passes(
                        &mut encoder,
                        world,
                        &setup,
                        &items,
                        &res_color,
                        &res_depth,
                        OFFSCREEN_COLOR_FORMAT,
                        setup.render_w,
                        setup.render_h,
                        prev_view_proj,
                        false,
                        false,
                        compute_mvec,
                    );
                    self.resample_blit.encode_blit(
                        &self.device,
                        &mut encoder,
                        &color_view,
                        OFFSCREEN_COLOR_FORMAT,
                    );
                } else {
                    self.encode_frame_color_passes(
                        &mut encoder,
                        world,
                        &setup,
                        &items,
                        &color_view,
                        &depth_view,
                        OFFSCREEN_COLOR_FORMAT,
                        w,
                        h,
                        prev_view_proj,
                        try_dlss,
                        want_rr,
                        compute_mvec,
                    );
                }
                if try_dlss {
                    self.ensure_dlss_out_initialized(&mut encoder);
                    self.queue.submit(std::iter::once(encoder.finish()));
                    let dlss_ok =
                        self.try_eval_native_dlss(&setup, prev_view_proj, w, h, want_rr, want_sr);
                    let mut post_enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("zulvox-offscreen-post-dlss"),
                            });
                    self.encode_post_dlss_or_fallback(
                        &mut post_enc,
                        &setup,
                        &color_view,
                        OFFSCREEN_COLOR_FORMAT,
                        w,
                        h,
                        prev_view_proj,
                        dlss_ok,
                    );
                    encoder = post_enc;
                } else {
                    self.streamline.set_dlss_sr_active(false);
                    self.streamline.set_dlss_rr_active(false);
                }
                if is_last {
                    let suppress_scene_ui = self
                        .overlay_doc
                        .as_ref()
                        .is_some_and(|d| self.overlay_is_modal || d.id == "gfx-overlay-modal");
                    if !suppress_scene_ui {
                        self.ui_pass.encode_scaled(
                            &self.device,
                            &self.queue,
                            &mut encoder,
                            &color_view,
                            OFFSCREEN_COLOR_FORMAT,
                            w,
                            h,
                            frame_ui_scale,
                            world,
                            self.hovered_ui.as_deref(),
                            self.pressed_ui.as_deref(),
                        );
                    }
                    if let Some(ref overlay_doc) = self.overlay_doc {
                        let empty_map = BTreeMap::new();
                        self.ui_pass.encode_document_slot_scaled(
                            &self.device,
                            &self.queue,
                            &mut encoder,
                            &color_view,
                            OFFSCREEN_COLOR_FORMAT,
                            w,
                            h,
                            frame_ui_scale,
                            overlay_doc,
                            &empty_map,
                            &empty_map,
                            self.overlay_hovered.as_deref(),
                            self.overlay_pressed.as_deref(),
                            1,
                        );
                    }
                    let read_buf = self.schedule_copy(&mut encoder, &color_tex, w, h, 4);
                    final_rgba = self.readback_bytes(encoder, &read_buf, w, h, 4)?;
                } else {
                    self.queue.submit(std::iter::once(encoder.finish()));
                    if total_frames > 1 {
                        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                    }
                }
                if try_dlss {
                    let _ = self.streamline.notify_common_present(None);
                }
                self.prev_view_proj = Some(setup.view_proj);
                self.frame_counter = self.frame_counter.wrapping_add(1);
            }
        }

        let img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(w, h, final_rgba)
            .ok_or_else(|| RenderError::Png("invalid RGBA buffer dimensions".to_string()))?;
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .map_err(|e| RenderError::Png(e.to_string()))?;

        Ok(RenderedFrame {
            png_bytes,
            width: w,
            height: h,
            tick: world.clock.tick,
            stamp: world.stamp(),
            adapter: self.adapter_name.clone(),
            backend: self.backend_name.clone(),
        })
    }

    pub fn inspect(
        &mut self,
        world: &World,
        req: &InspectRequest,
    ) -> Result<InspectReport, RenderError> {
        let w = req.width.unwrap_or(320).clamp(16, 1920);
        let h = req.height.unwrap_or(180).clamp(16, 1080);
        let alpha = req.alpha.unwrap_or(1.0);
        let cam = resolve_camera(world, w, h, alpha, req.camera.as_ref());
        let setup =
            self.build_frame_setup(world, &cam, cam.view_proj, w, h, false, false, [0.0, 0.0]);
        self.queue
            .write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&setup.uniforms));

        let color_format = if setup.postfx_active {
            HDR_COLOR_FORMAT
        } else {
            OFFSCREEN_COLOR_FORMAT
        };
        self.ensure_color_pipelines(color_format);

        let (items, id_to_entity) = self.prepare_draws(
            world,
            alpha,
            &cam,
            h,
            crate::graphics_ui::compute_effective_ui_scale(
                h,
                self.ui_scale as f64,
                &world.ui_config,
                world.ui_scale_override,
            ),
        );
        self.ensure_custom_pipelines(&items, color_format);
        if !items.is_empty() {
            self.ensure_draws_capacity(items.len());
            let uniforms: Vec<DrawUniform> = items.iter().map(|i| i.uniform).collect();
            self.queue
                .write_buffer(&self.draws_buf, 0, bytemuck::cast_slice(&uniforms));
        }

        let color_tex = self.create_tex(
            "inspect-color",
            w,
            h,
            OFFSCREEN_COLOR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let id_tex = self.create_tex(
            "inspect-id",
            w,
            h,
            ID_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let depth_m_tex = self.create_tex(
            "inspect-depth-m",
            w,
            h,
            LINEAR_DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let depth_tex = self.create_tex(
            "inspect-depth-hw",
            w,
            h,
            DEPTH_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let id_view = id_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_m_view = depth_m_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut enc_c = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inspect-color-enc"),
            });
        let prev_view_proj =
            self.resolve_prev_view_proj(world, w, h, req.camera.as_ref(), setup.view_proj);
        self.encode_shadow_for_items(&mut enc_c, &setup, &items);
        self.prepare_ibl_and_group3(world, &setup, color_format);
        self.encode_frame_color_passes(
            &mut enc_c,
            world,
            &setup,
            &items,
            &color_view,
            &depth_view,
            OFFSCREEN_COLOR_FORMAT,
            w,
            h,
            prev_view_proj,
            false,
            false,
            false,
        );
        let buf_c = self.schedule_copy(&mut enc_c, &color_tex, w, h, 4);
        let rgba = self.readback_bytes(enc_c, &buf_c, w, h, 4)?;

        let mut enc_id = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inspect-id-enc"),
            });
        self.encode_id_depth_pass(&mut enc_id, &id_view, &depth_m_view, &depth_view, &items);
        let buf_id = self.schedule_copy(&mut enc_id, &id_tex, w, h, 4);
        let id_bytes = self.readback_bytes(enc_id, &buf_id, w, h, 4)?;

        let mut enc_d = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inspect-depth-enc"),
            });
        let buf_d = self.schedule_copy(&mut enc_d, &depth_m_tex, w, h, 4);
        let depth_bytes = self.readback_bytes(enc_d, &buf_d, w, h, 4)?;

        let ids: Vec<u32> = id_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_ne_bytes(*c))
            .collect();
        let depths: Vec<f32> = depth_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();

        // Tone statistics
        let total_px = (w * h) as usize;
        let mut luma_sum = 0.0_f64;
        let mut dark_px = 0usize;
        let mut bright_px = 0usize;
        let first_px = [rgba[0], rgba[1], rgba[2]];
        let mut same_as_first = true;
        for chunk in rgba.as_chunks::<4>().0 {
            if chunk[0] != first_px[0] || chunk[1] != first_px[1] || chunk[2] != first_px[2] {
                same_as_first = false;
            }
            let l = (0.2126 * (chunk[0] as f64)
                + 0.7152 * (chunk[1] as f64)
                + 0.0722 * (chunk[2] as f64))
                / 255.0;
            luma_sum += l;
            if l < 0.05 {
                dark_px += 1;
            }
            if l > 0.92 {
                bright_px += 1;
            }
        }
        let mean_luma = (luma_sum / total_px.max(1) as f64) as f32;
        let tone = ToneStats {
            mean_luma,
            dark_fraction: dark_px as f32 / total_px.max(1) as f32,
            bright_fraction: bright_px as f32 / total_px.max(1) as f32,
            is_flat_black: mean_luma < 0.01 && dark_px == total_px,
            is_flat_color: same_as_first,
        };

        // Per-entity ID/Depth accumulation
        struct Acc {
            count: u32,
            min_x: u32,
            min_y: u32,
            max_x: u32,
            max_y: u32,
            sum_x: u64,
            sum_y: u64,
            min_d: f32,
            sum_d: f64,
        }
        let mut per_id: BTreeMap<u32, Acc> = BTreeMap::new();
        let mut sky_px = 0u32;
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let pid = ids[idx];
                if pid == 0 {
                    sky_px += 1;
                    continue;
                }
                let dm = depths[idx].max(0.0);
                let acc = per_id.entry(pid).or_insert(Acc {
                    count: 0,
                    min_x: x,
                    min_y: y,
                    max_x: x,
                    max_y: y,
                    sum_x: 0,
                    sum_y: 0,
                    min_d: dm,
                    sum_d: 0.0,
                });
                acc.count += 1;
                acc.min_x = acc.min_x.min(x);
                acc.min_y = acc.min_y.min(y);
                acc.max_x = acc.max_x.max(x);
                acc.max_y = acc.max_y.max(y);
                acc.sum_x += x as u64;
                acc.sum_y += y as u64;
                acc.min_d = acc.min_d.min(dm);
                acc.sum_d += dm as f64;
            }
        }

        let mut all_metrics: Vec<VisibleEntityMetrics> = per_id
            .iter()
            .filter_map(|(&pid, acc)| {
                let name = id_to_entity.get(pid as usize)?.clone()?;
                Some(VisibleEntityMetrics {
                    id: name,
                    pixel_count: acc.count,
                    screen_fraction: acc.count as f32 / total_px.max(1) as f32,
                    bbox_px: [acc.min_x, acc.min_y, acc.max_x, acc.max_y],
                    center_px: [
                        (acc.sum_x / acc.count as u64) as u32,
                        (acc.sum_y / acc.count as u64) as u32,
                    ],
                    min_depth_m: acc.min_d,
                    mean_depth_m: (acc.sum_d / acc.count as f64) as f32,
                })
            })
            .collect();
        all_metrics.sort_by(|a, b| {
            b.pixel_count
                .cmp(&a.pixel_count)
                .then_with(|| a.id.cmp(&b.id))
        });
        let visible_by_id: BTreeMap<String, &VisibleEntityMetrics> =
            all_metrics.iter().map(|m| (m.id.clone(), m)).collect();
        let visible_count = all_metrics.len();
        let top_visible: Vec<VisibleEntityMetrics> = all_metrics.iter().take(16).cloned().collect();

        // Focus entity audit (occlusion + ground gap)
        let focus_ids: Vec<String> = if req.focus.is_empty() {
            world
                .entities
                .values()
                .filter(|e| {
                    e.alive
                        && (e.components.contains_key("controller")
                            || e.components.contains_key("goal")
                            || e.tags
                                .iter()
                                .any(|t| t == "door" || t == "key" || t == "player"))
                })
                .map(|e| e.id.clone())
                .take(8)
                .collect()
        } else {
            req.focus.clone()
        };

        let mut focus = Vec::new();
        let mut warnings = Vec::new();
        for fid in focus_ids {
            let Some(ent) = world.entities.get(&fid) else {
                focus.push(FocusEntityAudit {
                    id: fid,
                    present: false,
                    alive: false,
                    visible: false,
                    in_frustum: false,
                    occluded: false,
                    occluder_id: None,
                    screen_fraction: 0.0,
                    projected_px: None,
                    ground_gap_m: None,
                });
                continue;
            };
            let (px, py, _vz, _in_front, in_bounds) =
                project_point(&cam, ent.world_transform.position, w, h);
            let screen_fraction = visible_by_id
                .get(&fid)
                .map(|m| m.screen_fraction)
                .unwrap_or(0.0);
            let (occluded, occluder_id) =
                if in_bounds && ent.alive && ent.visible && screen_fraction == 0.0 {
                    let ix = (px as u32).min(w - 1);
                    let iy = (py as u32).min(h - 1);
                    let pid = ids[(iy * w + ix) as usize];
                    let occ = id_to_entity
                        .get(pid as usize)
                        .and_then(|o| o.clone())
                        .filter(|o| o != &fid);
                    (occ.is_some(), occ)
                } else {
                    (false, None)
                };
            let ground_gap_m = if ent.alive && ent.components.contains_key("controller") {
                let sx = ent.world_transform.scale[0].abs();
                let sy = ent.world_transform.scale[1].abs();
                let sz = ent.world_transform.scale[2].abs();
                let bottom_offset = match ent.components.get("collider") {
                    Some(Component::Collider(c)) => match c.shape {
                        ColliderShape::Box => {
                            c.size.map(|s| s[1] * sy * 0.5).unwrap_or(0.5 * sy) - c.center[1] * sy
                        }
                        ColliderShape::Sphere => {
                            c.radius.unwrap_or(0.5) * sx.max(sy).max(sz) - c.center[1] * sy
                        }
                        ColliderShape::Capsule => {
                            let r = c.radius.unwrap_or(0.4) * sx.max(sz);
                            let total_h = c.height.unwrap_or(1.8) * sy;
                            let half_seg = ((total_h - 2.0 * r) * 0.5).max(0.01);
                            (half_seg + r) - c.center[1] * sy
                        }
                        ColliderShape::Cylinder => {
                            (c.height.unwrap_or(1.0) * sy * 0.5).max(0.01) - c.center[1] * sy
                        }
                        ColliderShape::Rect2d => {
                            c.size.map(|s| s[1] * sy * 0.5).unwrap_or(0.5 * sy) - c.center[1] * sy
                        }
                        ColliderShape::Circle2d => {
                            c.radius.unwrap_or(0.5) * sx.max(sy) - c.center[1] * sy
                        }
                        ColliderShape::Capsule2d => {
                            let r = c.radius.unwrap_or(0.4) * sx;
                            let total_h = c.height.unwrap_or(1.8) * sy;
                            let half_seg = ((total_h - 2.0 * r) * 0.5).max(0.01);
                            (half_seg + r) - c.center[1] * sy
                        }
                        _ => 0.0,
                    },
                    _ => 0.0,
                };
                world
                    .raycast_solid(
                        ent.world_transform.position,
                        [0.0, -1.0, 0.0],
                        40.0,
                        Some(&fid),
                    )
                    .map(|hit| (hit.distance - bottom_offset.max(0.0)).max(0.0))
            } else {
                None
            };
            if ent.alive && ent.visible {
                if !in_bounds {
                    warnings.push(format!(
                        "focus entity '{fid}' is outside the camera frustum"
                    ));
                } else if occluded {
                    warnings.push(format!(
                        "focus entity '{fid}' is occluded by {:?}",
                        occluder_id
                    ));
                } else if let Some(m) = visible_by_id.get(&fid)
                    && m.screen_fraction >= 0.005
                    && (m.bbox_px[0] == 0
                        || m.bbox_px[1] == 0
                        || m.bbox_px[2] >= w.saturating_sub(1)
                        || m.bbox_px[3] >= h.saturating_sub(1))
                {
                    warnings.push(format!(
                        "focus entity '{fid}' is clipped by viewport edge (bbox={:?})",
                        m.bbox_px
                    ));
                }
                if !ent.grounded
                    && let Some(gap) = ground_gap_m
                    && gap > 1.5
                {
                    warnings.push(format!(
                        "focus entity '{fid}' is floating {gap:.2}m above ground"
                    ));
                }
            }
            focus.push(FocusEntityAudit {
                id: fid,
                present: true,
                alive: ent.alive,
                visible: ent.visible,
                in_frustum: in_bounds,
                occluded,
                occluder_id,
                screen_fraction,
                projected_px: Some([px, py]),
                ground_gap_m,
            });
        }

        if tone.is_flat_black {
            warnings.push("rendered frame is flat black".to_string());
        } else if tone.is_flat_color {
            warnings.push("rendered frame is a single flat color".to_string());
        }
        if (tone.mean_luma > 0.78 && tone.dark_fraction < 0.01) || tone.bright_fraction > 0.45 {
            warnings.push(format!(
                "rendered frame appears overexposed/whiteout (meanLuma={:.3}, brightFraction={:.3}, darkFraction={:.3})",
                tone.mean_luma, tone.bright_fraction, tone.dark_fraction
            ));
        }

        let pixel_pick = req.pick.map(|[px, py]| {
            let ix = px.min(w - 1);
            let iy = py.min(h - 1);
            let idx = (iy * w + ix) as usize;
            let pid = ids[idx];
            let dm = depths[idx];
            let entity_id = id_to_entity.get(pid as usize).and_then(|o| o.clone());
            let (depth_m, world_pos) = if pid != 0 && dm >= 0.0 && dm.is_finite() {
                let (origin, dir) = pixel_ray(&cam, ix as f32 + 0.5, iy as f32 + 0.5, w, h);
                let wp = [
                    origin[0] + dir[0] * dm,
                    origin[1] + dir[1] * dm,
                    origin[2] + dir[2] * dm,
                ];
                (Some(dm), Some(wp))
            } else {
                (None, None)
            };
            PixelPick {
                x: ix,
                y: iy,
                entity_id,
                depth_m,
                world_pos,
            }
        });

        Ok(InspectReport {
            width: w,
            height: h,
            tick: world.clock.tick,
            camera_eye: cam.basis.eye,
            camera_target: cam.basis.target,
            projection: cam.basis.projection,
            sky_fraction: sky_px as f32 / total_px.max(1) as f32,
            visible_count,
            top_visible,
            focus,
            tone,
            pixel_pick,
            warnings,
        })
    }
}

fn resolve_anim_clip_name<'a>(asset: &'a zulvox_anim::SkinnedAsset, requested: &'a str) -> &'a str {
    if asset.clips.contains_key(requested) {
        requested
    } else if requested == "run" && asset.clips.contains_key("walk") {
        "walk"
    } else if asset.clips.contains_key("idle") {
        "idle"
    } else {
        requested
    }
}

fn resolve_interpolated_world_matrix<'a>(
    world: &'a World,
    id: &'a str,
    alpha: f32,
    cache: &mut HashMap<String, Mat4>,
    visiting: &mut Vec<&'a str>,
) -> Mat4 {
    if let Some(mat) = cache.get(id) {
        return *mat;
    }
    let Some(ent) = world.entities.get(id) else {
        return Mat4::IDENTITY;
    };
    let (lp, lr, ls) = interpolate_transform(&ent.prev_transform, &ent.transform, alpha);
    let local = Mat4::from_scale_rotation_translation(ls, lr, lp);
    let parent_mat = match ent.parent.as_deref() {
        Some(pid)
            if !pid.is_empty() && world.entities.contains_key(pid) && !visiting.contains(&pid) =>
        {
            visiting.push(id);
            let pm = resolve_interpolated_world_matrix(world, pid, alpha, cache, visiting);
            visiting.pop();
            pm
        }
        _ => Mat4::IDENTITY,
    };
    let world_mat = parent_mat * local;
    cache.insert(id.to_string(), world_mat);
    world_mat
}

pub(crate) fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex3D>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

/// Thread-safe `RenderBackend` wrapper sharing a single `WgpuRenderer` across Query API requests.
pub struct SharedWgpuRenderer(pub Mutex<WgpuRenderer>);

impl SharedWgpuRenderer {
    pub fn new_offscreen(project_root: Option<PathBuf>) -> Result<Self, RenderError> {
        Ok(Self(Mutex::new(WgpuRenderer::new_offscreen(project_root)?)))
    }

    pub fn render_png_accumulated(
        &self,
        world: &World,
        req: &RenderFrameRequest,
        pt_frames: u32,
    ) -> Result<RenderedFrame, String> {
        let mut r = self
            .0
            .lock()
            .map_err(|_| "renderer mutex poisoned".to_string())?;
        r.render_png_accumulated(world, req, pt_frames)
    }
}

impl RenderBackend for SharedWgpuRenderer {
    fn render_png(&self, world: &World, req: &RenderFrameRequest) -> Result<RenderedFrame, String> {
        let mut r = self
            .0
            .lock()
            .map_err(|_| "renderer mutex poisoned".to_string())?;
        r.render_png(world, req).map_err(|e| e.to_string())
    }

    fn inspect(&self, world: &World, req: &InspectRequest) -> Result<InspectReport, String> {
        let mut r = self
            .0
            .lock()
            .map_err(|_| "renderer mutex poisoned".to_string())?;
        r.inspect(world, req).map_err(|e| e.to_string())
    }

    fn adapter_info(&self) -> (String, String) {
        self.0
            .lock()
            .map(|r| r.adapter_info())
            .unwrap_or_else(|_| ("unknown".to_string(), "unknown".to_string()))
    }

    fn graphics_capabilities(&self) -> Option<GraphicsCapabilities> {
        self.0.lock().ok().map(|r| r.graphics_capabilities())
    }

    fn graphics_settings(&self) -> Option<GraphicsSettings> {
        self.0.lock().ok().and_then(|r| r.graphics_override.clone())
    }

    fn set_graphics_settings(
        &self,
        settings: Option<GraphicsSettings>,
    ) -> Result<GraphicsCapabilities, String> {
        let mut r = self
            .0
            .lock()
            .map_err(|_| "renderer mutex poisoned".to_string())?;
        Ok(r.set_graphics_settings(settings))
    }
}
