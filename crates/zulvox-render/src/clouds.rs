use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::VolumetricCloudsConfig;

use crate::postfx::{HDR_COLOR_FORMAT, HDR_DEPTH_FORMAT};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CloudUniforms {
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    /// `xyz` = normalized direction toward sun, `w` = `time_s`.
    pub sun_dir_time: [f32; 4],
    /// `coverage, density, altitude, thickness`.
    pub cloud_params: [f32; 4],
    /// `wind_dir.x, wind_dir.y, wind_speed, sun_scattering`.
    pub wind_params: [f32; 4],
    /// `steps, fog_density, ibl_intensity, 0.0`.
    pub misc_params: [f32; 4],
    pub fog_color: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CloudUniforms>() == 160);

const CLOUDS_SHADER_WGSL: &str = r#"
struct CloudUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_time: vec4<f32>,
    cloud_params: vec4<f32>,
    wind_params: vec4<f32>,
    misc_params: vec4<f32>,
    fog_color: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> cu: CloudUniforms;

struct CloudOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

struct CloudFragOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
}

@vertex
fn vs_clouds(@builtin(vertex_index) idx: u32) -> CloudOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let pos = positions[idx];
    var out: CloudOut;
    // Slightly in front of SkyboxPass (0.999999) and behind opaque geometry (< 0.999998).
    out.clip_pos = vec4<f32>(pos, 0.999998, 1.0);
    out.ndc = pos;
    return out;
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q = q + vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn noise3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    let q = vec3<f32>(
        dot(p, vec3<f32>(127.1, 311.7, 74.7)),
        dot(p, vec3<f32>(269.5, 183.3, 246.1)),
        dot(p, vec3<f32>(113.5, 271.9, 124.6)),
    );
    return fract(sin(q) * 43758.5453);
}

fn worley3d(p: vec3<f32>) -> f32 {
    let cell = floor(p);
    let frac_p = fract(p);
    var min_d = 1.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let off = vec3<f32>(f32(dx), f32(dy), f32(dz));
                let pt = off + hash33(cell + off) - frac_p;
                min_d = min(min_d, dot(pt, pt));
            }
        }
    }
    return clamp(1.0 - sqrt(min_d), 0.0, 1.0);
}

fn fbm_base_noise(p: vec3<f32>) -> f32 {
    var acc = 0.0;
    var amp = 0.55;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        acc = acc + amp * noise3d(q);
        q = q * 2.09 + vec3<f32>(17.1, 31.7, 11.3);
        amp = amp * 0.48;
    }
    return clamp(acc, 0.0, 1.0);
}

fn fbm_detail(p: vec3<f32>) -> f32 {
    return 0.65 * noise3d(p) + 0.35 * noise3d(p * 2.31 + vec3<f32>(5.2, 9.4, 2.7));
}

fn sample_density_light(p_rel: vec3<f32>, shell_alt: f32) -> f32 {
    let base_alt = max(cu.cloud_params.z, 10.0);
    let thick = max(cu.cloud_params.w, 8.0);
    let h_t = clamp((shell_alt - base_alt) / thick, 0.0, 1.0);
    let height_profile = smoothstep(0.0, 0.22, h_t) * (1.0 - smoothstep(0.58, 1.0, h_t));
    if (height_profile <= 0.001) {
        return 0.0;
    }

    let t = cu.sun_dir_time.w;
    let wind_dir = vec3<f32>(cu.wind_params.x, 0.0, cu.wind_params.y);
    let wind_offset = wind_dir * (cu.wind_params.z * t * 0.35);
    let q = (p_rel + wind_offset) * 0.0085;
    let base = fbm_base_noise(q) * 0.88 + 0.06;
    let cov = clamp(cu.cloud_params.x, 0.0, 1.0);
    let threshold = mix(0.68, 0.20, cov);
    let shape = clamp((base - threshold) / max(1.0 - threshold, 0.08), 0.0, 1.0) * height_profile;
    return shape * max(cu.cloud_params.y, 0.0);
}

fn sample_density(p_rel: vec3<f32>, shell_alt: f32) -> f32 {
    let base_alt = max(cu.cloud_params.z, 10.0);
    let thick = max(cu.cloud_params.w, 8.0);
    let h_t = clamp((shell_alt - base_alt) / thick, 0.0, 1.0);
    let height_profile = smoothstep(0.0, 0.22, h_t) * (1.0 - smoothstep(0.58, 1.0, h_t));
    if (height_profile <= 0.001) {
        return 0.0;
    }

    let t = cu.sun_dir_time.w;
    let wind_dir = vec3<f32>(cu.wind_params.x, 0.0, cu.wind_params.y);
    let wind_offset = wind_dir * (cu.wind_params.z * t * 0.35);

    let scale = 0.0085;
    let q = (p_rel + wind_offset) * scale;
    let base_n = fbm_base_noise(q);
    let cov = clamp(cu.cloud_params.x, 0.0, 1.0);
    let threshold = mix(0.68, 0.20, cov);
    // Early-reject empty sky regions before evaluating expensive 3D Worley cells.
    if (base_n * 0.68 + 0.40 <= threshold) {
        return 0.0;
    }

    let w_fbm = 0.72 * worley3d(q * 1.55) + 0.28 * worley3d(q * 3.1 + vec3<f32>(3.1, 7.2, 5.4));
    let base = clamp(base_n * 0.68 + w_fbm * 0.50 - 0.12, 0.0, 1.0);
    var shape = clamp((base - threshold) / max(1.0 - threshold, 0.08), 0.0, 1.0);
    shape = shape * height_profile;
    if (shape <= 0.001) {
        return 0.0;
    }

    let detail = fbm_detail(q * 3.1 + vec3<f32>(0.0, t * 0.005, 0.0));
    let eroded = max(shape - (1.0 - detail) * 0.24 * (1.0 - shape), 0.0);
    return eroded * max(cu.cloud_params.y, 0.0);
}

fn hg_phase(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_t, 0.001);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn intersect_sphere_far(ro_y: f32, rd: vec3<f32>, radius: f32) -> f32 {
    let b = ro_y * rd.y;
    let c = ro_y * ro_y - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) {
        return -1.0;
    }
    return -b + sqrt(disc);
}

fn light_march(p_rel: vec3<f32>, shell_alt: f32, sun_dir: vec3<f32>) -> f32 {
    let thick = max(cu.cloud_params.w, 8.0);
    let step_len = thick * 0.16;
    var optical = 0.0;
    for (var s = 0; s < 4; s = s + 1) {
        let d_off = (f32(s) + 0.5) * step_len;
        let sp = p_rel + sun_dir * d_off;
        let s_alt = shell_alt + sun_dir.y * d_off;
        optical = optical + sample_density_light(sp, s_alt) * step_len;
    }
    return optical * 0.085;
}

@fragment
fn fs_clouds(in: CloudOut) -> CloudFragOut {
    var out: CloudFragOut;
    out.color = vec4<f32>(0.0);
    // Target 1 write_mask is empty; preserve cleared g_normal_rough.b == -1.0.
    out.normal_rough = vec4<f32>(0.0, 0.0, -1.0, 0.0);

    if (cu.cloud_params.x <= 0.001 || cu.cloud_params.y <= 0.001) {
        return out;
    }

    let p_near = cu.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let p_far = cu.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let nw = select(1.0, 1.0 / p_near.w, abs(p_near.w) > 1e-6);
    let fw = select(1.0, 1.0 / p_far.w, abs(p_far.w) > 1e-6);
    let rd = normalize(p_far.xyz * fw - p_near.xyz * nw);

    if (rd.y <= 0.015) {
        return out;
    }

    let r_planet = 3500.0;
    let base_alt = max(cu.cloud_params.z, 10.0);
    let thick = max(cu.cloud_params.w, 8.0);
    let cam_y = max(cu.camera_pos.y, 0.0);
    let ro_y = r_planet + cam_y;

    let t_in = intersect_sphere_far(ro_y, rd, r_planet + base_alt);
    let t_out = intersect_sphere_far(ro_y, rd, r_planet + base_alt + thick);
    if (t_out <= 0.0) {
        return out;
    }
    let t_start = select(max(t_in, 0.0), 0.0, cam_y >= base_alt && cam_y <= base_alt + thick);
    let max_march = 2200.0;
    if (t_start >= max_march) {
        return out;
    }
    let t_end = min(t_out, t_start + 520.0);
    let span = max(t_end - t_start, 0.0);
    if (span <= 1e-3) {
        return out;
    }

    let steps = clamp(i32(round(cu.misc_params.x)), 8, 24);
    let dt = span / f32(steps);
    let ign = fract(
        52.9829189
            * fract(dot(
                floor(in.clip_pos.xy) + vec2<f32>(cu.sun_dir_time.w * 17.0, cu.sun_dir_time.w * 31.0),
                vec2<f32>(0.06711056, 0.00583715),
            )),
    );

    let sun_dir = normalize(cu.sun_dir_time.xyz);
    let cos_theta = dot(rd, sun_dir);
    let scatter = clamp(cu.wind_params.w, 0.0, 2.0);
    let phase = mix(hg_phase(cos_theta, -0.22), hg_phase(cos_theta, 0.62), 0.72) * (0.45 + 0.95 * scatter) + 0.25;

    let sun_elev = clamp(sun_dir.y, -0.2, 1.0);
    let sun_top = mix(vec3<f32>(1.35, 0.62, 0.28), vec3<f32>(1.45, 1.28, 1.04), smoothstep(-0.05, 0.45, sun_elev));
    let sky_bot = mix(vec3<f32>(0.14, 0.16, 0.28), vec3<f32>(0.32, 0.42, 0.64), smoothstep(-0.05, 0.45, sun_elev));
    let ibl_scale = max(cu.misc_params.z, 0.35);

    var transmittance = 1.0;
    var accum = vec3<f32>(0.0);
    for (var i = 0; i < 24; i = i + 1) {
        if (i >= steps) {
            break;
        }
        let t = t_start + (f32(i) + ign) * dt;
        let p_rel = vec3<f32>(cu.camera_pos.x, 0.0, cu.camera_pos.z) + rd * t;
        let r_pt = length(vec3<f32>(rd.x * t, ro_y + rd.y * t, rd.z * t));
        let shell_alt = r_pt - r_planet;
        let d = sample_density(p_rel, shell_alt);
        if (d > 0.002) {
            let tau_sun = light_march(p_rel, shell_alt, sun_dir);
            let beer = exp(-tau_sun);
            let powder = 1.0 - exp(-2.2 * tau_sun);
            let multi_scatter = beer * (0.55 + 0.9 * powder) + exp(-tau_sun * 0.28) * 0.28;
            let h_t = clamp((shell_alt - base_alt) / thick, 0.0, 1.0);

            let lit = sun_top * multi_scatter * phase + sky_bot * mix(0.65, 1.25, h_t);
            let alpha_step = 1.0 - exp(-d * dt * 0.052);
            accum = accum + lit * ibl_scale * transmittance * alpha_step;
            transmittance = transmittance * (1.0 - alpha_step);
            if (transmittance < 0.02) {
                break;
            }
        }
    }

    let opacity = clamp(1.0 - transmittance, 0.0, 1.0);
    if (opacity <= 0.001) {
        return out;
    }

    let horizon_fade = smoothstep(0.01, 0.22, rd.y);
    let dist_fade = 1.0 - smoothstep(1300.0, max_march, t_start);
    let final_fade = horizon_fade * dist_fade;

    let fog_d = max(cu.misc_params.y, 0.0);
    var rgb = accum * final_fade;
    let alpha = opacity * final_fade;
    if (fog_d > 0.0) {
        let fog_mix = clamp(1.0 - exp(-fog_d * min(t_start * 0.08, 40.0)), 0.0, 0.65);
        rgb = mix(rgb, cu.fog_color.rgb * alpha, fog_mix);
    }
    out.color = vec4<f32>(max(rgb, vec3<f32>(0.0)), alpha);
    return out;
}
"#;

pub struct VolumetricCloudsPass {
    uniform_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
}

impl VolumetricCloudsPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-clouds-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<CloudUniforms>() as u64),
                },
                count: None,
            }],
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-clouds-ubo"),
            contents: bytemuck::bytes_of(&CloudUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-clouds-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-clouds-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-clouds-shader"),
            source: wgpu::ShaderSource::Wgsl(CLOUDS_SHADER_WGSL.into()),
        });
        let premultiplied = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-clouds-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_clouds"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: HDR_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_clouds"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: HDR_COLOR_FORMAT,
                        blend: Some(premultiplied),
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
            bg,
            pipeline,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_uniforms(
        &self,
        queue: &wgpu::Queue,
        cfg: &VolumetricCloudsConfig,
        view_proj: Mat4,
        camera_pos: [f32; 3],
        sun_dir_to_sun: Vec3,
        time_s: f32,
        fog_color_density: [f32; 4],
        ibl_intensity: f32,
    ) {
        let sun = sun_dir_to_sun.normalize_or(Vec3::new(0.45, 0.72, 0.52).normalize());
        let wlen = (cfg.wind_dir[0] * cfg.wind_dir[0] + cfg.wind_dir[1] * cfg.wind_dir[1]).sqrt();
        let (wx, wz) = if wlen > 1e-4 {
            (cfg.wind_dir[0] / wlen, cfg.wind_dir[1] / wlen)
        } else {
            (1.0, 0.0)
        };
        let u = CloudUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
            sun_dir_time: [sun.x, sun.y, sun.z, time_s],
            cloud_params: [
                cfg.coverage.clamp(0.0, 1.0),
                cfg.density.max(0.0),
                cfg.altitude.max(10.0),
                cfg.thickness.max(8.0),
            ],
            wind_params: [
                wx,
                wz,
                cfg.wind_speed.max(0.0),
                cfg.sun_scattering.clamp(0.0, 2.0),
            ],
            misc_params: [
                ((cfg.steps as f32 * 0.625).round() as u32).clamp(8, 24) as f32,
                fog_color_density[3].max(0.0),
                if ibl_intensity > 0.01 {
                    ibl_intensity
                } else {
                    1.0
                },
                0.0,
            ],
            fog_color: [
                fog_color_density[0],
                fog_color_density[1],
                fog_color_density[2],
                1.0,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clouds_shader_uses_optimized_march_budget_and_validates() {
        assert!(CLOUDS_SHADER_WGSL.contains("transmittance < 0.02"));
        assert!(CLOUDS_SHADER_WGSL.contains("clamp(i32(round(cu.misc_params.x)), 8, 24)"));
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
                label: Some("zulvox-clouds-test-dev"),
                ..Default::default()
            }))
        else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CLOUDS_SHADER_WGSL"),
            source: wgpu::ShaderSource::Wgsl(CLOUDS_SHADER_WGSL.into()),
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            panic!("CLOUDS_SHADER_WGSL validation failed: {err}");
        }
    }
}
