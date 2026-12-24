//! Localized cubemap reflection probes (`texture_cube_array`) blending over global IBL (`v2.3.0`).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::{IblPreset, ReflectionProbeComponent, ReflectionProbeShape};

use crate::geometry::parse_hex_color_linear;
use crate::ibl::{
    CpuCubemap, IBL_IRRADIANCE_RES, IBL_MIP_COUNT, convolve_irradiance, eval_procedural_env,
    prefilter_mip,
};
use crate::postfx::HDR_COLOR_FORMAT;

pub const MAX_REFLECTION_PROBES: usize = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuReflectionProbe {
    /// `xyz = center`, `w = shape (0 = box, 1 = sphere)`.
    pub center_shape: [f32; 4],
    /// `xyz = box extents` (or `xxx = radius`), `w = blend_distance`.
    pub extents_blend: [f32; 4],
    /// `rgb = linear tint`, `w = intensity`.
    pub tint_intensity: [f32; 4],
    /// `x = cos_rot`, `y = sin_rot`, `z = box_projection (0/1)`, `w = 0`.
    pub rot_boxproj: [f32; 4],
    pub inv_model: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ProbeUniforms {
    /// `x = active_count`, `y = max_prefilter_lod_bits`, `z = 0`, `w = 0`.
    pub count_pad: [u32; 4],
    pub probes: [GpuReflectionProbe; MAX_REFLECTION_PROBES],
}

const _: () = assert!(std::mem::size_of::<GpuReflectionProbe>() == 128);
const _: () = assert!(std::mem::size_of::<ProbeUniforms>() == 16 + 128 * 4);

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct ProbeBakeKey {
    preset: u8,
    resolution: u32,
    sky_q: [i32; 3],
    sun_q: [i32; 3],
}

struct BakedProbeMaps {
    irradiance: CpuCubemap,
    prefilter_mips: Vec<CpuCubemap>,
}

fn preset_id(p: IblPreset) -> u8 {
    match p {
        IblPreset::ProceduralSky => 0,
        IblPreset::Studio => 1,
        IblPreset::Sunset => 2,
        IblPreset::Night => 3,
        IblPreset::Equirect => 4,
    }
}

fn q3(v: [f32; 3]) -> [i32; 3] {
    [
        (v[0] * 100.0).round() as i32,
        (v[1] * 100.0).round() as i32,
        (v[2] * 100.0).round() as i32,
    ]
}

pub struct ActiveProbeInput<'a> {
    pub id: &'a str,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub probe: &'a ReflectionProbeComponent,
}

pub struct ReflectionProbeManager {
    pub uniform_buf: wgpu::Buffer,
    _irr_tex: wgpu::Texture,
    pub irradiance_array_view: wgpu::TextureView,
    _pref_tex: wgpu::Texture,
    pub prefilter_array_view: wgpu::TextureView,
    pub generation: u64,
    pub active_count: u32,
    bake_cache: HashMap<ProbeBakeKey, BakedProbeMaps>,
    last_signature: Vec<u64>,
    pref_res: u32,
}

impl ReflectionProbeManager {
    pub fn new(device: &wgpu::Device) -> Self {
        let init_u = ProbeUniforms::zeroed();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-reflection-probes-u"),
            contents: bytemuck::bytes_of(&init_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let pref_res = 64u32;
        let (irr_tex, irr_view) =
            Self::create_cube_array(device, "zulvox-probe-irr-array", IBL_IRRADIANCE_RES, 1);
        let (pref_tex, pref_view) =
            Self::create_cube_array(device, "zulvox-probe-pref-array", pref_res, IBL_MIP_COUNT);

        Self {
            uniform_buf,
            _irr_tex: irr_tex,
            irradiance_array_view: irr_view,
            _pref_tex: pref_tex,
            prefilter_array_view: pref_view,
            generation: 1,
            active_count: 0,
            bake_cache: HashMap::new(),
            last_signature: Vec::new(),
            pref_res,
        }
    }

    fn create_cube_array(
        device: &wgpu::Device,
        label: &str,
        size: u32,
        mips: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: (MAX_REFLECTION_PROBES * 6) as u32,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::CubeArray),
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(wgpu::TextureViewDimension::CubeArray),
            array_layer_count: Some((MAX_REFLECTION_PROBES * 6) as u32),
            ..wgpu::TextureViewDescriptor::default()
        });
        (tex, view)
    }

    fn ensure_baked(
        &mut self,
        preset: IblPreset,
        sky_color: [f32; 3],
        sun_dir_to_sun: Vec3,
    ) -> ProbeBakeKey {
        let key = ProbeBakeKey {
            preset: preset_id(preset),
            resolution: self.pref_res,
            sky_q: q3(sky_color),
            sun_q: q3(sun_dir_to_sun.to_array()),
        };
        if !self.bake_cache.contains_key(&key) {
            let env = CpuCubemap::from_fn(self.pref_res, |d| {
                eval_procedural_env(preset, d, sky_color, sun_dir_to_sun)
            });
            let irradiance = convolve_irradiance(&env);
            let mut prefilter_mips = Vec::with_capacity(IBL_MIP_COUNT as usize);
            for mip in 0..IBL_MIP_COUNT {
                let sz = (self.pref_res >> mip).max(4);
                let rough = mip as f32 / (IBL_MIP_COUNT - 1) as f32;
                prefilter_mips.push(prefilter_mip(&env, sz, rough));
            }
            self.bake_cache.insert(
                key.clone(),
                BakedProbeMaps {
                    irradiance,
                    prefilter_mips,
                },
            );
        }
        key
    }

    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        mut inputs: Vec<ActiveProbeInput<'_>>,
        sky_color: [f32; 3],
        sun_dir_to_sun: Vec3,
    ) {
        inputs.sort_by(|a, b| {
            b.probe
                .priority
                .cmp(&a.probe.priority)
                .then_with(|| a.id.cmp(b.id))
        });
        inputs.truncate(MAX_REFLECTION_PROBES);

        let mut u = ProbeUniforms::zeroed();
        u.count_pad = [inputs.len() as u32, 0, 0, 0];
        let mut sig = Vec::with_capacity(inputs.len() * 2 + 2);
        sig.push(inputs.len() as u64);
        for (i, item) in inputs.iter().enumerate() {
            let p = item.probe;
            let pos = Vec3::from_array(item.position);
            let rot = Quat::from_xyzw(
                item.rotation[0],
                item.rotation[1],
                item.rotation[2],
                item.rotation[3],
            )
            .normalize();
            let model = Mat4::from_rotation_translation(rot, pos);
            let inv_model = model.inverse();
            let tint = p
                .tint
                .as_deref()
                .map(parse_hex_color_linear)
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let rad = p.rotation_deg.to_radians();
            let shape_f = match p.shape {
                ReflectionProbeShape::Box => 0.0,
                ReflectionProbeShape::Sphere => 1.0,
            };
            let ext = match p.shape {
                ReflectionProbeShape::Box => p.extents,
                ReflectionProbeShape::Sphere => [p.radius, p.radius, p.radius],
            };
            u.probes[i] = GpuReflectionProbe {
                center_shape: [pos.x, pos.y, pos.z, shape_f],
                extents_blend: [ext[0], ext[1], ext[2], p.blend_distance.max(0.0)],
                tint_intensity: [tint[0], tint[1], tint[2], p.intensity.max(0.0)],
                rot_boxproj: [
                    rad.cos(),
                    rad.sin(),
                    if p.box_projection { 1.0 } else { 0.0 },
                    0.0,
                ],
                inv_model: inv_model.to_cols_array_2d(),
            };
            sig.push(preset_id(p.preset) as u64);
            let sq = q3(sky_color);
            sig.push(((sq[0] as u64) << 32) ^ ((sq[1] as u64) << 16) ^ (sq[2] as u64));
        }

        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        self.active_count = inputs.len() as u32;

        if sig != self.last_signature {
            for (slot, item) in inputs.iter().enumerate() {
                let bkey = self.ensure_baked(item.probe.preset, sky_color, sun_dir_to_sun);
                let maps = &self.bake_cache[&bkey];
                let base_layer = (slot * 6) as u32;
                for face in 0..6usize {
                    let bytes = maps.irradiance.to_rgba16f_face_bytes(face);
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &self._irr_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: base_layer + face as u32,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        &bytes,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(IBL_IRRADIANCE_RES * 8),
                            rows_per_image: Some(IBL_IRRADIANCE_RES),
                        },
                        wgpu::Extent3d {
                            width: IBL_IRRADIANCE_RES,
                            height: IBL_IRRADIANCE_RES,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                for (mip, cm) in maps.prefilter_mips.iter().enumerate() {
                    let sz = cm.size;
                    for face in 0..6usize {
                        let bytes = cm.to_rgba16f_face_bytes(face);
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &self._pref_tex,
                                mip_level: mip as u32,
                                origin: wgpu::Origin3d {
                                    x: 0,
                                    y: 0,
                                    z: base_layer + face as u32,
                                },
                                aspect: wgpu::TextureAspect::All,
                            },
                            &bytes,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(sz * 8),
                                rows_per_image: Some(sz),
                            },
                            wgpu::Extent3d {
                                width: sz,
                                height: sz,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
            }
            self.last_signature = sig;
            self.generation += 1;
        }
    }
}
