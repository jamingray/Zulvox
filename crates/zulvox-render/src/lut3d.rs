//! Pure-Rust Adobe `.cube` 3D LUT parser, `postFxVolume` evaluator, and SDR 2D grading pass (`v3.3.0`).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use zulvox_contract::{Component, PostFxVolumeComponent, PostFxVolumeShape};
use zulvox_sim::World;

/// Parsed 3D RGB lookup table (`N×N×N` samples stored as tightly packed `RGBA8` texels).
#[derive(Debug, Clone)]
pub struct CubeLut3d {
    pub size: u32,
    pub rgba: Vec<u8>,
}

/// Parses an Adobe `.cube` 3D LUT file (`LUT_3D_SIZE` `2..=65`, `N^3` RGB entries).
pub fn parse_cube_lut(text: &str) -> Result<CubeLut3d, String> {
    let mut size: Option<usize> = None;
    let mut domain_min = [0.0f32; 3];
    let mut domain_max = [1.0f32; 3];
    let mut raw_rgb: Vec<[f32; 3]> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("LUT_3D_SIZE") {
            let n = rest
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid LUT_3D_SIZE '{rest}'"))?;
            if !(2..=65).contains(&n) {
                return Err(format!("LUT_3D_SIZE {n} out of range 2..=65"));
            }
            size = Some(n);
            raw_rgb.reserve(n * n * n);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("DOMAIN_MIN") {
            let vals: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            if vals.len() == 3 {
                domain_min = [vals[0], vals[1], vals[2]];
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("DOMAIN_MAX") {
            let vals: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            if vals.len() == 3 {
                domain_max = [vals[0], vals[1], vals[2]];
            }
            continue;
        }
        if trimmed.starts_with("TITLE") || trimmed.starts_with("LUT_1D_SIZE") {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() != 3 {
            return Err(format!("expected 3 RGB floats per entry, got '{trimmed}'"));
        }
        let r: f32 = parts[0]
            .parse()
            .map_err(|_| format!("invalid float '{}' in LUT", parts[0]))?;
        let g: f32 = parts[1]
            .parse()
            .map_err(|_| format!("invalid float '{}' in LUT", parts[1]))?;
        let b: f32 = parts[2]
            .parse()
            .map_err(|_| format!("invalid float '{}' in LUT", parts[2]))?;
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            return Err("non-finite float in LUT".to_string());
        }
        raw_rgb.push([r, g, b]);
    }

    let n = size.ok_or_else(|| "missing LUT_3D_SIZE header".to_string())?;
    let expected = n * n * n;
    if raw_rgb.len() != expected {
        return Err(format!(
            "LUT_3D_SIZE {n} expects {expected} RGB entries, found {}",
            raw_rgb.len()
        ));
    }

    let mut rgba = Vec::with_capacity(expected * 4);
    for [r, g, b] in raw_rgb {
        let nr = ((r - domain_min[0]) / (domain_max[0] - domain_min[0]).max(1e-5)).clamp(0.0, 1.0);
        let ng = ((g - domain_min[1]) / (domain_max[1] - domain_min[1]).max(1e-5)).clamp(0.0, 1.0);
        let nb = ((b - domain_min[2]) / (domain_max[2] - domain_min[2]).max(1e-5)).clamp(0.0, 1.0);
        rgba.push((nr * 255.0 + 0.5) as u8);
        rgba.push((ng * 255.0 + 0.5) as u8);
        rgba.push((nb * 255.0 + 0.5) as u8);
        rgba.push(255);
    }

    Ok(CubeLut3d {
        size: n as u32,
        rgba,
    })
}

/// Generates an identity `size×size×size` 3D LUT texture.
pub fn identity_lut_3d(size: u32) -> CubeLut3d {
    let n = size.clamp(2, 17);
    let mut rgba = Vec::with_capacity((n * n * n * 4) as usize);
    let denom = (n - 1) as f32;
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                rgba.push(((r as f32 / denom) * 255.0 + 0.5) as u8);
                rgba.push(((g as f32 / denom) * 255.0 + 0.5) as u8);
                rgba.push(((b as f32 / denom) * 255.0 + 0.5) as u8);
                rgba.push(255);
            }
        }
    }
    CubeLut3d { size: n, rgba }
}

/// Uploads a [`CubeLut3d`] as a `wgpu::Texture` (`TextureDimension::D3`, `Rgba8Unorm`).
pub fn upload_lut_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    lut: &CubeLut3d,
) -> (wgpu::Texture, wgpu::TextureView) {
    let n = lut.size.max(2);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: n,
            height: n,
            depth_or_array_layers: n,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &lut.rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(n * 4),
            rows_per_image: Some(n),
        },
        wgpu::Extent3d {
            width: n,
            height: n,
            depth_or_array_layers: n,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    });
    (tex, view)
}

/// Blended grading overrides computed from all enabled `postFxVolume` entities.
#[derive(Debug, Clone, Default)]
pub struct ResolvedPostFxGrade {
    pub active: bool,
    pub exposure: Option<f32>,
    pub bloom_intensity: Option<f32>,
    pub vignette: Option<f32>,
    pub saturation: Option<f32>,
    pub contrast: Option<f32>,
    pub temperature: f32,
    pub tint: f32,
    pub lut_asset: Option<String>,
    pub lut_intensity: f32,
}

fn volume_weight(cam: [f32; 3], pos: [f32; 3], cfg: &PostFxVolumeComponent) -> f32 {
    if cfg.global {
        return 1.0;
    }
    let dx = cam[0] - pos[0];
    let dy = cam[1] - pos[1];
    let dz = cam[2] - pos[2];
    let dist_out = match cfg.shape {
        PostFxVolumeShape::Box => {
            let qx = (dx.abs() - cfg.extents[0]).max(0.0);
            let qy = (dy.abs() - cfg.extents[1]).max(0.0);
            let qz = (dz.abs() - cfg.extents[2]).max(0.0);
            (qx * qx + qy * qy + qz * qz).sqrt()
        }
        PostFxVolumeShape::Sphere => ((dx * dx + dy * dy + dz * dz).sqrt() - cfg.radius).max(0.0),
    };
    if dist_out <= 0.0 {
        1.0
    } else if cfg.blend_distance > 1e-4 && dist_out < cfg.blend_distance {
        1.0 - dist_out / cfg.blend_distance
    } else {
        0.0
    }
}

/// Evaluates enabled `postFxVolume` components sorted by ascending priority and blends smoothly.
pub fn evaluate_postfx_volumes(world: &World, camera_pos: [f32; 3]) -> ResolvedPostFxGrade {
    let mut vols: Vec<(i32, &str, [f32; 3], &PostFxVolumeComponent)> = Vec::new();
    for (id, ent) in &world.entities {
        if !ent.alive {
            continue;
        }
        if let Some(Component::PostFxVolume(pv)) = ent.components.get("postFxVolume")
            && pv.enabled
        {
            vols.push((pv.priority, id.as_str(), ent.world_transform.position, pv));
        }
    }
    vols.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));

    let mut out = ResolvedPostFxGrade::default();
    for (_, _, pos, pv) in vols {
        let w = volume_weight(camera_pos, pos, pv);
        if w <= 1e-4 {
            continue;
        }
        out.active = true;
        if let Some(v) = pv.exposure {
            let base = out.exposure.unwrap_or(1.0);
            out.exposure = Some(base + (v - base) * w);
        }
        if let Some(v) = pv.bloom_intensity {
            let base = out.bloom_intensity.unwrap_or(0.35);
            out.bloom_intensity = Some(base + (v - base) * w);
        }
        if let Some(v) = pv.vignette {
            let base = out.vignette.unwrap_or(0.2);
            out.vignette = Some(base + (v - base) * w);
        }
        if let Some(v) = pv.saturation {
            let base = out.saturation.unwrap_or(1.0);
            out.saturation = Some(base + (v - base) * w);
        }
        if let Some(v) = pv.contrast {
            let base = out.contrast.unwrap_or(1.0);
            out.contrast = Some(base + (v - base) * w);
        }
        if let Some(v) = pv.temperature {
            out.temperature += (v - out.temperature) * w;
        }
        if let Some(v) = pv.tint {
            out.tint += (v - out.tint) * w;
        }
        if let Some(ref lut) = pv.lut_asset {
            out.lut_asset = Some(lut.clone());
            out.lut_intensity = (pv.lut_intensity * w).clamp(0.0, 1.0);
        }
    }
    out
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Grade2dUniforms {
    /// `exposure, contrast, saturation, vignette`
    params0: [f32; 4],
    /// `temperature, tint, lut_intensity, lut_size`
    params1: [f32; 4],
}

const GRADE_2D_WGSL: &str = r#"
struct Grade2dUniforms {
    params0: vec4<f32>,
    params1: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u: Grade2dUniforms;
@group(0) @binding(1)
var t_src: texture_2d<f32>;
@group(0) @binding(2)
var t_lut: texture_3d<f32>;
@group(0) @binding(3)
var s_lin: sampler;

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> FsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[idx];
    var out: FsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_main(in: FsOut) -> @location(0) vec4<f32> {
    var col = textureSample(t_src, s_lin, in.uv).rgb * max(u.params0.x, 0.0);
    let temp = u.params1.x;
    let tint = u.params1.y;
    col = max(col * vec3<f32>(1.0 + temp * 0.16, 1.0 - tint * 0.10, 1.0 - temp * 0.16), vec3<f32>(0.0));
    col = max((col - vec3<f32>(0.5)) * max(u.params0.y, 0.0) + vec3<f32>(0.5), vec3<f32>(0.0));
    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    col = max(mix(vec3<f32>(luma), col, max(u.params0.z, 0.0)), vec3<f32>(0.0));
    let lut_w = clamp(u.params1.z, 0.0, 1.0);
    if (lut_w > 0.001) {
        let sz = max(u.params1.w, 2.0);
        let scale = (sz - 1.0) / sz;
        let offset = 0.5 / sz;
        let lut_uv = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)) * scale + vec3<f32>(offset);
        let graded = textureSampleLevel(t_lut, s_lin, lut_uv, 0.0).rgb;
        col = mix(col, graded, lut_w);
    }
    let centered = in.uv - vec2<f32>(0.5);
    let vig = 1.0 - clamp(u.params0.w, 0.0, 1.0) * smoothstep(0.45, 1.45, length(centered * 2.0));
    return vec4<f32>(clamp(col * vig, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

/// Lightweight SDR fullscreen color-grading & 3D LUT pass used by 2D/non-HDR scenes.
pub struct PostFx2dGradePass {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    copy_tex: Option<(
        u32,
        u32,
        wgpu::TextureFormat,
        wgpu::Texture,
        wgpu::TextureView,
    )>,
}

impl PostFx2dGradePass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-grade-2d-wgsl"),
            source: wgpu::ShaderSource::Wgsl(GRADE_2D_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-grade-2d-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-grade-2d-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-grade-2d-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-grade-2d-u"),
            contents: bytemuck::bytes_of(&Grade2dUniforms {
                params0: [1.0, 1.0, 1.0, 0.0],
                params1: [0.0, 0.0, 0.0, 2.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            shader,
            bgl,
            layout,
            sampler,
            uniform_buf,
            pipelines: HashMap::new(),
            copy_tex: None,
        }
    }

    /// Ensures an internal SDR render target usable as both attachment and shader source
    /// (works on swapchain surfaces lacking `COPY_SRC`).
    pub fn ensure_offscreen_target(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> &wgpu::TextureView {
        let w = width.max(1);
        let h = height.max(1);
        let need_copy = !matches!(
            &self.copy_tex,
            Some((cw, ch, cf, _, _)) if *cw == w && *ch == h && *cf == format
        );
        if need_copy {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-grade-2d-src"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.copy_tex = Some((w, h, format, tex, view));
        }
        &self.copy_tex.as_ref().unwrap().4
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blit_graded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        grade: &ResolvedPostFxGrade,
        lut_view: &wgpu::TextureView,
        lut_size: u32,
    ) {
        let pipe = self.pipelines.entry(format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("zulvox-grade-2d-pipe"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_main"),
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
        });
        let src_view = &self.copy_tex.as_ref().expect("ensure_offscreen_target").4;
        let uniforms = Grade2dUniforms {
            params0: [
                grade.exposure.unwrap_or(1.0),
                grade.contrast.unwrap_or(1.0),
                grade.saturation.unwrap_or(1.0),
                grade.vignette.unwrap_or(0.0),
            ],
            params1: [
                grade.temperature,
                grade.tint,
                if grade.lut_asset.is_some() {
                    grade.lut_intensity
                } else {
                    0.0
                },
                lut_size.max(2) as f32,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-grade-2d-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-grade-2d-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(pipe);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_tex: &wgpu::Texture,
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        grade: &ResolvedPostFxGrade,
        lut_view: &wgpu::TextureView,
        lut_size: u32,
    ) {
        if !grade.active {
            return;
        }
        let need_copy = !matches!(
            &self.copy_tex,
            Some((w, h, f, _, _)) if *w == width && *h == height && *f == format
        );
        if need_copy {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-grade-2d-src"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.copy_tex = Some((width, height, format, tex, view));
        }
        let pipe = self.pipelines.entry(format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("zulvox-grade-2d-pipe"),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some("fs_main"),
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
        });
        let (_, _, _, src_tex, src_view) = self.copy_tex.as_ref().unwrap();
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: src_tex,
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
        let uniforms = Grade2dUniforms {
            params0: [
                grade.exposure.unwrap_or(1.0),
                grade.contrast.unwrap_or(1.0),
                grade.saturation.unwrap_or(1.0),
                grade.vignette.unwrap_or(0.0),
            ],
            params1: [
                grade.temperature,
                grade.tint,
                if grade.lut_asset.is_some() {
                    grade.lut_intensity
                } else {
                    0.0
                },
                lut_size.max(2) as f32,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-grade-2d-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-grade-2d-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(pipe);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw(0..3, 0..1);
    }
}
