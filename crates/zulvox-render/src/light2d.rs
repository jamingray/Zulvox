//! 2D dynamic lighting, tangent-space normal mapping, analytical 2D AABB shadow occluders,
//! and parallax support (`v2.2.0`).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::{Light2dComponent, Light2dKind, TilemapComponent};

use crate::geometry::parse_hex_color_linear;
use crate::postfx::HDR_COLOR_FORMAT;
use crate::renderer::{DEPTH_FORMAT, vertex_layout};

pub const MAX_LIGHTS_2D: usize = 32;
pub const MAX_OCCLUDERS_2D: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuLight2d {
    /// `xy` = world position, `z` = radius (point/spot), `w` = unused.
    pub pos_radius: [f32; 4],
    /// `xy` = normalized emission direction, `z` = cos(outer half-angle), `w` = cos(inner half-angle).
    pub dir_cone: [f32; 4],
    /// `rgb` = linear color, `a` = intensity.
    pub color_intensity: [f32; 4],
    /// `x` = kind (0=point, 1=spot, 2=directional), `y` = cast_shadows (0/1), `z` = Z height, `w` = shadow_softness.
    pub params: [f32; 4],
}

impl GpuLight2d {
    pub fn from_component(pos: [f32; 3], l: &Light2dComponent) -> Self {
        let kind_f = match l.kind {
            Light2dKind::Point => 0.0,
            Light2dKind::Spot => 1.0,
            Light2dKind::Directional => 2.0,
        };
        let dir_raw = l.direction.unwrap_or([0.0, -1.0]);
        let d = Vec2::new(dir_raw[0], dir_raw[1]).normalize_or(Vec2::new(0.0, -1.0));
        let half_rad = (l.cone_angle_deg.unwrap_or(60.0).clamp(1.0, 360.0) * 0.5).to_radians();
        let cos_outer = half_rad.cos();
        let cos_inner = (half_rad * 0.7).cos().max(cos_outer + 0.001).min(0.9999);
        let col = parse_hex_color_linear(&l.color);
        Self {
            pos_radius: [pos[0], pos[1], l.radius.max(0.01), 0.0],
            dir_cone: [d.x, d.y, cos_outer, cos_inner],
            color_intensity: [col[0], col[1], col[2], l.intensity.max(0.0)],
            params: [
                kind_f,
                if l.cast_shadows { 1.0 } else { 0.0 },
                l.height.unwrap_or(1.2).max(0.0),
                l.shadow_softness.unwrap_or(0.08).max(0.0),
            ],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuOccluder2d {
    /// `min_x, min_y, max_x, max_y` in world XY coordinates.
    pub bounds: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Light2dFrameUniforms {
    /// `rgb` = linear ambient color, `a` = ambient intensity.
    pub ambient: [f32; 4],
    /// `x` = light_count, `y` = occluder_count.
    pub counts: [u32; 4],
    pub lights: [GpuLight2d; MAX_LIGHTS_2D],
}

impl Default for Light2dFrameUniforms {
    fn default() -> Self {
        Self {
            ambient: [1.0, 1.0, 1.0, 1.0],
            counts: [0; 4],
            lights: [GpuLight2d::zeroed(); MAX_LIGHTS_2D],
        }
    }
}

/// Extracts horizontally merged world-space 2D shadow occluders from `solid: true` layers of `tm`.
pub fn extract_tilemap_occluders(
    tm: &TilemapComponent,
    world_pos: Vec3,
    scale: Vec3,
) -> Vec<GpuOccluder2d> {
    let cw = tm.cell_size[0] * scale.x;
    let ch = tm.cell_size[1] * scale.y;
    if cw <= 1e-5 || ch <= 1e-5 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut layers: Vec<_> = tm.layers.iter().filter(|l| l.solid).collect();
    layers.sort_by_key(|l| l.sort_layer);
    for layer in layers {
        let num_rows = layer.rows.len();
        for (ri, row_str) in layer.rows.iter().enumerate() {
            let y0 = world_pos.y + ((num_rows - 1 - ri) as f32) * ch;
            let y1 = y0 + ch;
            let mut run_start: Option<usize> = None;
            let chars: Vec<char> = row_str.chars().collect();
            for (ci, &sym) in chars.iter().enumerate() {
                let is_solid = sym != ' ' && tm.legend.contains_key(&sym.to_string());
                match (run_start, is_solid) {
                    (None, true) => run_start = Some(ci),
                    (Some(s), false) => {
                        out.push(GpuOccluder2d {
                            bounds: [
                                world_pos.x + (s as f32) * cw,
                                y0,
                                world_pos.x + (ci as f32) * cw,
                                y1,
                            ],
                        });
                        run_start = None;
                        if out.len() >= MAX_OCCLUDERS_2D {
                            return out;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(s) = run_start {
                out.push(GpuOccluder2d {
                    bounds: [
                        world_pos.x + (s as f32) * cw,
                        y0,
                        world_pos.x + (chars.len() as f32) * cw,
                        y1,
                    ],
                });
                if out.len() >= MAX_OCCLUDERS_2D {
                    return out;
                }
            }
        }
    }
    out
}

pub const LIGHT2D_SHADER_WGSL: &str = r#"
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

struct GpuLight2d {
    pos_radius: vec4<f32>,
    dir_cone: vec4<f32>,
    color_intensity: vec4<f32>,
    params: vec4<f32>,
}

struct GpuOccluder2d {
    bounds: vec4<f32>,
}

struct Light2dFrameUniforms {
    ambient: vec4<f32>,
    counts: vec4<u32>,
    lights: array<GpuLight2d, 32>,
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
var<uniform> light2d: Light2dFrameUniforms;
@group(3) @binding(1)
var<storage, read> occluders: array<GpuOccluder2d>;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) vert_color: vec4<f32>,
    @location(3) @interpolate(flat) draw_idx: u32,
}

struct HdrFragmentOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
}

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> VertexOut {
    let d = draws[instance_idx];
    let wp = d.model * vec4<f32>(in.pos, 1.0);
    var out: VertexOut;
    out.clip_pos = frame.view_proj * wp;
    out.world_pos = wp.xyz;
    out.uv = in.uv;
    out.vert_color = in.color;
    out.draw_idx = instance_idx;
    return out;
}

fn segment_hits_aabb_2d(p: vec2<f32>, q: vec2<f32>, b: vec4<f32>) -> bool {
    let eps = 0.002;
    let min_x = b.x - eps;
    let min_y = b.y - eps;
    let max_x = b.z + eps;
    let max_y = b.w + eps;

    // Skip occluders containing the fragment or light endpoint so solid wall tiles and
    // occluder sprites receive direct light instead of shadowing themselves.
    let p_inside = p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y;
    let q_inside = q.x >= min_x && q.x <= max_x && q.y >= min_y && q.y <= max_y;
    if (p_inside || q_inside) {
        return false;
    }

    let d = q - p;
    var t_min = 0.02;
    var t_max = 0.98;

    if (abs(d.x) < 1e-6) {
        if (p.x < b.x || p.x > b.z) {
            return false;
        }
    } else {
        let inv_x = 1.0 / d.x;
        var tx1 = (b.x - p.x) * inv_x;
        var tx2 = (b.z - p.x) * inv_x;
        if (tx1 > tx2) {
            let tmp = tx1;
            tx1 = tx2;
            tx2 = tmp;
        }
        t_min = max(t_min, tx1);
        t_max = min(t_max, tx2);
        if (t_min > t_max) {
            return false;
        }
    }

    if (abs(d.y) < 1e-6) {
        if (p.y < b.y || p.y > b.w) {
            return false;
        }
    } else {
        let inv_y = 1.0 / d.y;
        var ty1 = (b.y - p.y) * inv_y;
        var ty2 = (b.w - p.y) * inv_y;
        if (ty1 > ty2) {
            let tmp = ty1;
            ty1 = ty2;
            ty2 = tmp;
        }
        t_min = max(t_min, ty1);
        t_max = min(t_max, ty2);
        if (t_min > t_max) {
            return false;
        }
    }

    return t_max >= t_min;
}

fn shadow_factor_ray(p: vec2<f32>, light_target: vec2<f32>, occ_count: u32) -> f32 {
    for (var i = 0u; i < occ_count; i = i + 1u) {
        if (segment_hits_aabb_2d(p, light_target, occluders[i].bounds)) {
            return 0.0;
        }
    }
    return 1.0;
}

fn compute_shadow_2d(p: vec2<f32>, light_pos: vec2<f32>, softness: f32, occ_count: u32) -> f32 {
    if (occ_count == 0u) {
        return 1.0;
    }
    if (softness <= 0.001) {
        return shadow_factor_ray(p, light_pos, occ_count);
    }
    let dir = light_pos - p;
    let len = max(length(dir), 1e-4);
    let perp = vec2<f32>(-dir.y, dir.x) / len;
    let s0 = shadow_factor_ray(p, light_pos, occ_count);
    let s1 = shadow_factor_ray(p, light_pos + perp * softness, occ_count);
    let s2 = shadow_factor_ray(p, light_pos - perp * softness, occ_count);
    return (s0 * 2.0 + s1 + s2) * 0.25;
}

fn shade_lit_2d(in: VertexOut) -> HdrFragmentOut {
    let d = draws[in.draw_idx];
    let tex_sample = textureSample(t_albedo, s_albedo, in.uv);
    let normal_sample = textureSample(t_normal, s_pbr, in.uv);
    var eff_tex = tex_sample;
    if (d.map_flags.w > 0.5) {
        let r_lin = clamp(tex_sample.r, 0.0, 1.0);
        let idx = select(
            r_lin * 12.92,
            1.055 * pow(r_lin, 1.0 / 2.4) - 0.055,
            r_lin > 0.0031308,
        );
        let lut_w = max(d.custom_params[3].x, 1.0);
        let lut_u = (clamp(idx, 0.0, 1.0) * (lut_w - 1.0) + 0.5) / lut_w;
        let lut_col = textureSampleLevel(t_emissive, s_albedo, vec2<f32>(lut_u, 0.5), 0.0);
        eff_tex = vec4<f32>(lut_col.rgb, lut_col.a * tex_sample.a);
    }
    let albedo_rgba = mix(vec4<f32>(1.0), eff_tex, d.pbr_flags.w) * d.base_color * in.vert_color;
    if (albedo_rgba.a < 0.01) {
        discard;
    }

    var n = vec3<f32>(0.0, 0.0, 1.0);
    if (d.map_flags.x > 0.5) {
        var map_n = normal_sample.rgb * 2.0 - vec3<f32>(1.0);
        if (d.map_flags.y > 0.5) {
            map_n.x = -map_n.x;
        }
        if (d.map_flags.z > 0.5) {
            map_n.y = -map_n.y;
        }
        let rotated = (d.normal_mat * vec4<f32>(map_n, 0.0)).xyz;
        n = normalize(vec3<f32>(rotated.xy, max(rotated.z, 0.05)));
    }

    var total_light = light2d.ambient.rgb * light2d.ambient.a;
    let light_count = min(light2d.counts.x, 32u);
    let occ_count = min(light2d.counts.y, 256u);
    let frag_xy = in.world_pos.xy;

    for (var i = 0u; i < light_count; i = i + 1u) {
        let l = light2d.lights[i];
        let kind = l.params.x;
        let cast_shadows = l.params.y > 0.5;
        let z_height = l.params.z;
        let softness = l.params.w;

        var atten = 1.0;
        var l_vec = vec3<f32>(0.0, 0.0, 1.0);
        var shadow = 1.0;

        if (kind > 1.5) {
            // Directional 2D light: emission direction points along l.dir_cone.xy.
            let emit_dir = normalize(l.dir_cone.xy);
            l_vec = normalize(vec3<f32>(-emit_dir.x, -emit_dir.y, max(z_height, 0.15)));
            if (cast_shadows && occ_count > 0u) {
                shadow = compute_shadow_2d(frag_xy, frag_xy - emit_dir * 40.0, softness, occ_count);
            }
        } else {
            let to_light = l.pos_radius.xy - frag_xy;
            let dist = length(to_light);
            let radius = max(l.pos_radius.z, 0.01);
            if (dist >= radius) {
                continue;
            }
            let u = clamp(1.0 - dist / radius, 0.0, 1.0);
            atten = u * u * (3.0 - 2.0 * u);
            l_vec = normalize(vec3<f32>(to_light.x, to_light.y, max(z_height, 0.05)));

            if (kind > 0.5) {
                // Spot light cone attenuation.
                let from_light = select(vec2<f32>(0.0, -1.0), -to_light / max(dist, 1e-4), dist > 1e-4);
                let cos_ang = dot(from_light, normalize(l.dir_cone.xy));
                let outer = l.dir_cone.z;
                let inner = l.dir_cone.w;
                atten = atten * clamp((cos_ang - outer) / max(inner - outer, 0.001), 0.0, 1.0);
            }

            if (cast_shadows && atten > 0.001 && occ_count > 0u) {
                shadow = compute_shadow_2d(frag_xy, l.pos_radius.xy, softness, occ_count);
            }
        }

        let ndotl = max(dot(n, l_vec), 0.0);
        // Subtle half-Lambert floor preserves silhouette legibility on flat sprites when lit near edge-on.
        let diffuse = select(ndotl, mix(0.15, 1.0, ndotl), d.map_flags.x <= 0.5);
        total_light = total_light + l.color_intensity.rgb * l.color_intensity.a * atten * diffuse * shadow;
    }

    var out: HdrFragmentOut;
    out.color = vec4<f32>(albedo_rgba.rgb * total_light, albedo_rgba.a);
    // Negative roughness skips 3D SSAO/SSR passes.
    out.normal_rough = vec4<f32>(0.0, 0.0, -1.0, 0.0);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return shade_lit_2d(in).color;
}

@fragment
fn fs_main_hdr(in: VertexOut) -> HdrFragmentOut {
    return shade_lit_2d(in);
}
"#;

pub struct Light2dPipelines {
    pub tilemap: wgpu::RenderPipeline,
    pub sprite: wgpu::RenderPipeline,
}

pub struct Light2dPass {
    shader: wgpu::ShaderModule,
    group3_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    occluder_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipelines: HashMap<wgpu::TextureFormat, Light2dPipelines>,
}

impl Light2dPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-light2d-shader"),
            source: wgpu::ShaderSource::Wgsl(LIGHT2D_SHADER_WGSL.into()),
        });
        let group3_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-light2d-bgl"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let default_u = Light2dFrameUniforms::default();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-light2d-uniform-buf"),
            contents: bytemuck::bytes_of(&default_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let empty_occ = vec![GpuOccluder2d::zeroed(); MAX_OCCLUDERS_2D];
        let occluder_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-light2d-occluder-buf"),
            contents: bytemuck::cast_slice(&empty_occ),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-light2d-bg"),
            layout: &group3_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: occluder_buf.as_entire_binding(),
                },
            ],
        });
        Self {
            shader,
            group3_layout,
            uniform_buf,
            occluder_buf,
            bind_group,
            pipelines: HashMap::new(),
        }
    }

    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn pipelines_for(&self, format: wgpu::TextureFormat) -> Option<&Light2dPipelines> {
        self.pipelines.get(&format)
    }

    pub fn upload(
        &self,
        queue: &wgpu::Queue,
        ambient: [f32; 4],
        lights: &[GpuLight2d],
        occluders: &[GpuOccluder2d],
    ) {
        let l_count = lights.len().min(MAX_LIGHTS_2D);
        let o_count = occluders.len().min(MAX_OCCLUDERS_2D);
        let mut u = Light2dFrameUniforms {
            ambient,
            counts: [l_count as u32, o_count as u32, 0, 0],
            lights: [GpuLight2d::zeroed(); MAX_LIGHTS_2D],
        };
        u.lights[..l_count].copy_from_slice(&lights[..l_count]);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        if o_count > 0 {
            queue.write_buffer(
                &self.occluder_buf,
                0,
                bytemuck::cast_slice(&occluders[..o_count]),
            );
        }
    }

    pub fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        frame_bgl: &wgpu::BindGroupLayout,
        draws_bgl: &wgpu::BindGroupLayout,
        tex_bgl: &wgpu::BindGroupLayout,
    ) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let is_hdr_mrt = format == HDR_COLOR_FORMAT;
        let entry_point = if is_hdr_mrt { "fs_main_hdr" } else { "fs_main" };
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-light2d-layout"),
            bind_group_layouts: &[
                Some(frame_bgl),
                Some(draws_bgl),
                Some(tex_bgl),
                Some(&self.group3_layout),
            ],
            immediate_size: 0,
        });
        let make = |label: &str, alpha_blend: bool, depth_write: bool| {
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
                    write_mask: wgpu::ColorWrites::empty(),
                }),
            ];
            let targets: &[Option<wgpu::ColorTargetState>] = if is_hdr_mrt {
                &targets_mrt
            } else {
                &targets_single
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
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
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some(entry_point),
                    targets,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let tilemap = make("zulvox-light2d-tilemap", false, true);
        let sprite = make("zulvox-light2d-sprite", true, false);
        self.pipelines
            .insert(format, Light2dPipelines { tilemap, sprite });
    }
}
