use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f32::consts::{PI, TAU};
use std::num::NonZeroU64;
use std::path::Path;
use std::time::UNIX_EPOCH;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use zulvox_contract::{AssetDecl, IblConfig, IblPreset};

use crate::postfx::HDR_COLOR_FORMAT;

pub const IBL_MIP_COUNT: u32 = 5;
pub const IBL_MAX_PREFILTER_LOD: f32 = (IBL_MIP_COUNT - 1) as f32;
pub const IBL_IRRADIANCE_RES: u32 = 16;
pub const IBL_BRDF_LUT_RES: u32 = 64;
pub const IBL_MIN_RES: u32 = 32;
pub const IBL_MAX_RES: u32 = 512;
const IBL_MAX_HDR_VAL: f32 = 16.0;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const DEFAULT_SUN_DIR_TO_SUN: Vec3 = Vec3::new(0.45, 0.72, 0.52);

/// Converts a 32-bit IEEE-754 float into a 16-bit IEEE-754 half-float (`binary16`),
/// clamping `NaN` to `+0.0`, `±Inf` and overflow to `±65504.0`, and `-0.0` to `+0.0`.
pub fn f32_to_f16(v: f32) -> u16 {
    if v.is_nan() {
        return 0;
    }
    if v == 0.0 {
        return 0;
    }
    if v.is_infinite() {
        return if v.is_sign_negative() { 0xfbff } else { 0x7bff };
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;

    if exp < -24 {
        return 0;
    }
    if exp < -14 {
        // Subnormal f16 with round-to-nearest-even.
        let m = mant | 0x0080_0000;
        let shift = (-14 - exp + 13) as u32;
        let half = 1u32 << (shift - 1);
        let sticky = (m & (half - 1)) != 0;
        let mut q = m >> shift;
        if (m & half) != 0 && (sticky || (q & 1) != 0) {
            q += 1;
        }
        if q == 0 {
            return 0;
        }
        return sign | (q as u16);
    }

    let mut e16 = (exp + 15) as u32;
    let mut q = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
        if q == 1024 {
            q = 0;
            e16 += 1;
        }
    }
    if e16 >= 31 {
        return sign | 0x7bff;
    }
    sign | ((e16 as u16) << 10) | (q as u16)
}

fn pack_rgba16f(rgb: [f32; 3], a: f32) -> [u8; 8] {
    let r = f32_to_f16(rgb[0]).to_le_bytes();
    let g = f32_to_f16(rgb[1]).to_le_bytes();
    let b = f32_to_f16(rgb[2]).to_le_bytes();
    let aa = f32_to_f16(a).to_le_bytes();
    [r[0], r[1], g[0], g[1], b[0], b[1], aa[0], aa[1]]
}

fn clamp_hdr_rgb(c: [f32; 3], max_val: f32) -> [f32; 3] {
    [
        if c[0].is_finite() {
            c[0].clamp(0.0, max_val)
        } else {
            0.0
        },
        if c[1].is_finite() {
            c[1].clamp(0.0, max_val)
        } else {
            0.0
        },
        if c[2].is_finite() {
            c[2].clamp(0.0, max_val)
        } else {
            0.0
        },
    ]
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
    ]
}

/// WebGPU / DX12 cubemap face direction matching WGSL `texture_cube<f32>` sampling coordinates.
///
/// Face order: `0 = +X, 1 = -X, 2 = +Y, 3 = -Y, 4 = +Z, 5 = -Z`, with `(u, v) ∈ [-1, 1]^2`.
pub fn cube_face_dir(face: usize, u: f32, v: f32) -> Vec3 {
    let raw = match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    };
    raw.normalize_or(Vec3::Y)
}

/// Inverse of [`cube_face_dir`] mapping a world direction to `(face, u, v)` with `u, v ∈ [-1, 1]`.
pub fn cube_dir_to_face_uv(dir: Vec3) -> (usize, f32, f32) {
    let ax = dir.x.abs();
    let ay = dir.y.abs();
    let az = dir.z.abs();
    if ax >= ay && ax >= az {
        let inv = 1.0 / ax.max(1e-6);
        if dir.x >= 0.0 {
            (0, -dir.z * inv, -dir.y * inv)
        } else {
            (1, dir.z * inv, -dir.y * inv)
        }
    } else if ay >= az {
        let inv = 1.0 / ay.max(1e-6);
        if dir.y >= 0.0 {
            (2, dir.x * inv, dir.z * inv)
        } else {
            (3, dir.x * inv, -dir.z * inv)
        }
    } else {
        let inv = 1.0 / az.max(1e-6);
        if dir.z >= 0.0 {
            (4, dir.x * inv, -dir.y * inv)
        } else {
            (5, -dir.x * inv, -dir.y * inv)
        }
    }
}

/// Linear RGB equirectangular environment image.
#[derive(Debug, Clone)]
pub struct EquirectImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 3]>,
}

impl EquirectImage {
    /// Bilinearly samples the equirectangular map with horizontal wrap and vertical clamp.
    pub fn sample(&self, dir: Vec3) -> [f32; 3] {
        let d = dir.normalize_or(Vec3::Y);
        let u = (d.z.atan2(d.x) / TAU + 0.5).rem_euclid(1.0);
        let v = (d.y.clamp(-1.0, 1.0).acos() / PI).clamp(0.0, 1.0);
        let w = self.width as i32;
        let h = self.height as i32;
        let fx = u * self.width as f32 - 0.5;
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, (h - 1).max(0) as f32);
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let ix0 = x0.rem_euclid(w) as usize;
        let ix1 = (x0 + 1).rem_euclid(w) as usize;
        let iy0 = y0.clamp(0, h - 1) as usize;
        let iy1 = (y0 + 1).clamp(0, h - 1) as usize;
        let stride = self.width as usize;

        let c00 = self.pixels[iy0 * stride + ix0];
        let c10 = self.pixels[iy0 * stride + ix1];
        let c01 = self.pixels[iy1 * stride + ix0];
        let c11 = self.pixels[iy1 * stride + ix1];
        let top = lerp3(c00, c10, tx);
        let bot = lerp3(c01, c11, tx);
        lerp3(top, bot, ty)
    }
}

/// Decodes a Radiance `.hdr` (RGBE) buffer supporting both uncompressed and new-style RLE scanlines.
pub fn decode_hdr_rgbe(bytes: &[u8]) -> Result<EquirectImage, String> {
    let mut pos = 0usize;
    let read_line = |pos: &mut usize| -> Result<&str, String> {
        let start = *pos;
        let rel_end = bytes[start..]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| "truncated HDR header".to_string())?;
        let end = start + rel_end;
        *pos = end + 1;
        let line_bytes = if end > start && bytes[end - 1] == b'\r' {
            &bytes[start..end - 1]
        } else {
            &bytes[start..end]
        };
        std::str::from_utf8(line_bytes).map_err(|e| format!("invalid HDR header UTF-8: {e}"))
    };

    let magic = read_line(&mut pos)?;
    if !magic.starts_with("#?RADIANCE") && !magic.starts_with("#?RGBE") {
        return Err(format!("unsupported HDR magic header: {magic}"));
    }

    let mut format_ok = false;
    let mut exposure = 1.0_f32;
    loop {
        let line = read_line(&mut pos)?;
        if line.is_empty() {
            break;
        }
        if line.starts_with('#') {
            continue;
        }
        if let Some(fmt) = line.strip_prefix("FORMAT=") {
            if fmt.trim() != "32-bit_rle_rgbe" {
                return Err(format!("unsupported HDR format: {fmt}"));
            }
            format_ok = true;
        } else if let Some(exp_str) = line.strip_prefix("EXPOSURE=")
            && let Ok(val) = exp_str.trim().parse::<f32>()
            && val.is_finite()
            && val > 0.0
        {
            exposure *= val;
        }
    }
    if !format_ok {
        return Err("HDR header missing FORMAT=32-bit_rle_rgbe".to_string());
    }

    let res_line = read_line(&mut pos)?;
    let parts: Vec<&str> = res_line.split_whitespace().collect();
    if parts.len() != 4 {
        return Err(format!("invalid HDR resolution line: {res_line}"));
    }
    let y_flip = match parts[0] {
        "-Y" => false,
        "+Y" => true,
        other => return Err(format!("unsupported HDR Y axis token: {other}")),
    };
    let height: usize = parts[1]
        .parse()
        .map_err(|e| format!("invalid HDR height: {e}"))?;
    let x_flip = match parts[2] {
        "+X" => false,
        "-X" => true,
        other => return Err(format!("unsupported HDR X axis token: {other}")),
    };
    let width: usize = parts[3]
        .parse()
        .map_err(|e| format!("invalid HDR width: {e}"))?;
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(format!("HDR dimensions out of range: {width}x{height}"));
    }

    let inv_exposure = if exposure > 1e-6 { 1.0 / exposure } else { 1.0 };
    let mut pixels = vec![[0.0_f32; 3]; width * height];
    let mut scanline = vec![[0u8; 4]; width];

    for row in 0..height {
        let is_new_rle = (8..=0x7fff).contains(&width)
            && pos + 4 <= bytes.len()
            && bytes[pos] == 2
            && bytes[pos + 1] == 2
            && (bytes[pos + 2] & 0x80) == 0
            && (((bytes[pos + 2] as usize) << 8) | (bytes[pos + 3] as usize)) == width;

        if is_new_rle {
            pos += 4;
            for ch in 0..4usize {
                let mut col = 0usize;
                while col < width {
                    if pos >= bytes.len() {
                        return Err("truncated HDR RLE scanline".to_string());
                    }
                    let code = bytes[pos];
                    pos += 1;
                    if code > 128 {
                        let count = (code - 128) as usize;
                        if count == 0 || col + count > width || pos >= bytes.len() {
                            return Err("corrupt HDR RLE run".to_string());
                        }
                        let val = bytes[pos];
                        pos += 1;
                        for px in &mut scanline[col..col + count] {
                            px[ch] = val;
                        }
                        col += count;
                    } else {
                        let count = code as usize;
                        if count == 0 || col + count > width || pos + count > bytes.len() {
                            return Err("corrupt HDR RLE literal run".to_string());
                        }
                        for i in 0..count {
                            scanline[col + i][ch] = bytes[pos + i];
                        }
                        pos += count;
                        col += count;
                    }
                }
            }
        } else {
            let needed = width * 4;
            if pos + needed > bytes.len() {
                return Err("truncated uncompressed HDR scanline".to_string());
            }
            for (col, px) in scanline.iter_mut().enumerate().take(width) {
                let base = pos + col * 4;
                *px = [
                    bytes[base],
                    bytes[base + 1],
                    bytes[base + 2],
                    bytes[base + 3],
                ];
            }
            pos += needed;
        }

        let dst_y = if y_flip { height - 1 - row } else { row };
        for (col, rgbe) in scanline.iter().enumerate() {
            let dst_x = if x_flip { width - 1 - col } else { col };
            let rgb = if rgbe[3] == 0 {
                [0.0, 0.0, 0.0]
            } else {
                let scale = 2.0_f32.powi(rgbe[3] as i32 - (128 + 8)) * inv_exposure;
                clamp_hdr_rgb(
                    [
                        rgbe[0] as f32 * scale,
                        rgbe[1] as f32 * scale,
                        rgbe[2] as f32 * scale,
                    ],
                    IBL_MAX_HDR_VAL * 4.0,
                )
            };
            pixels[dst_y * width + dst_x] = rgb;
        }
    }

    Ok(EquirectImage {
        width: width as u32,
        height: height as u32,
        pixels,
    })
}

/// Decodes a `.png` or `.jpeg` equirectangular image into linear float RGB.
pub fn decode_ldr_equirect(bytes: &[u8]) -> Result<EquirectImage, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("failed to decode equirectangular image: {e}"))?
        .to_rgb8();
    let (width, height) = img.dimensions();
    if width == 0 || height == 0 {
        return Err("equirectangular image has zero dimensions".to_string());
    }
    let pixels = img
        .pixels()
        .map(|p| {
            [
                srgb_u8_to_linear(p[0]),
                srgb_u8_to_linear(p[1]),
                srgb_u8_to_linear(p[2]),
            ]
        })
        .collect();
    Ok(EquirectImage {
        width,
        height,
        pixels,
    })
}

fn hash_u32_3(x: i32, y: i32, z: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(374_761_393);
    h = h.wrapping_add((y as u32).wrapping_mul(668_265_263));
    h = h.wrapping_add((z as u32).wrapping_mul(2_147_483_647));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

/// Evaluates one of the 4 deterministic procedural HDR environment presets along unit direction `dir`.
pub fn eval_procedural_env(
    preset: IblPreset,
    dir: Vec3,
    sky_color: [f32; 3],
    sun_dir_to_sun: Vec3,
) -> [f32; 3] {
    let d = dir.normalize_or(Vec3::Y);
    let sun = sun_dir_to_sun.normalize_or(DEFAULT_SUN_DIR_TO_SUN.normalize());

    match preset {
        IblPreset::ProceduralSky | IblPreset::Equirect => {
            let zenith = [
                sky_color[0] * 0.72 + 0.04,
                sky_color[1] * 0.82 + 0.09,
                sky_color[2] * 1.05 + 0.19,
            ];
            let horizon = [
                sky_color[0] * 0.92 + 0.40,
                sky_color[1] * 0.96 + 0.45,
                sky_color[2] * 1.02 + 0.54,
            ];
            let sun_cos = d.dot(sun).max(0.0);
            let mie_glow = sun_cos.powf(8.0) * 0.52 + sun_cos.powf(64.0) * 1.35;
            let sun_disc = smoothstep(0.9960, 0.9990, sun_cos) * 10.0;
            let sun_col = [1.0, 0.93, 0.80];

            let horizon_fade = smoothstep(-0.08, 0.08, d.y);
            if d.y >= 0.0 {
                let h_mix = (1.0 - d.y).powf(2.6);
                let base = lerp3(zenith, horizon, h_mix);
                clamp_hdr_rgb(
                    [
                        base[0] + sun_col[0] * (mie_glow + sun_disc) * horizon_fade,
                        base[1] + sun_col[1] * (mie_glow + sun_disc) * horizon_fade,
                        base[2] + sun_col[2] * (mie_glow + sun_disc) * horizon_fade,
                    ],
                    IBL_MAX_HDR_VAL,
                )
            } else {
                let nadir = [
                    0.14 + sky_color[0] * 0.12,
                    0.12 + sky_color[1] * 0.10,
                    0.10 + sky_color[2] * 0.09,
                ];
                let g_mix = (-d.y).powf(0.55);
                let base = lerp3(horizon, nadir, g_mix);
                clamp_hdr_rgb(
                    [
                        base[0] + sun_col[0] * mie_glow * horizon_fade,
                        base[1] + sun_col[1] * mie_glow * horizon_fade,
                        base[2] + sun_col[2] * mie_glow * horizon_fade,
                    ],
                    IBL_MAX_HDR_VAL,
                )
            }
        }
        IblPreset::Studio => {
            let floor = [0.055, 0.068, 0.090];
            let horizon = [0.16, 0.18, 0.22];
            let ceiling = [0.085, 0.10, 0.13];
            let mut col = if d.y >= 0.0 {
                lerp3(horizon, ceiling, d.y.powf(0.75))
            } else {
                lerp3(horizon, floor, (-d.y).powf(0.65))
            };

            // Overhead cool-white key softbox.
            if d.y > 0.35 {
                let sx = (d.x / d.y).abs();
                let sz = (d.z / d.y).abs();
                let rect = (1.0 - smoothstep(0.55, 0.78, sx)) * (1.0 - smoothstep(0.32, 0.52, sz));
                let k = rect * smoothstep(0.35, 0.55, d.y);
                col[0] += k * 5.2;
                col[1] += k * 5.6;
                col[2] += k * 6.3;
            }
            // Warm side rim strip on +X/+Z.
            let rim_dir = Vec3::new(0.88, 0.24, 0.40).normalize();
            let rim = smoothstep(0.84, 0.96, d.dot(rim_dir));
            col[0] += rim * 4.8;
            col[1] += rim * 3.1;
            col[2] += rim * 1.5;

            // Soft cool fill panel on -X/+Z.
            let fill_dir = Vec3::new(-0.84, 0.20, 0.50).normalize();
            let fill = smoothstep(0.74, 0.93, d.dot(fill_dir));
            col[0] += fill * 1.6;
            col[1] += fill * 2.2;
            col[2] += fill * 3.1;

            // Subtle rear separation strip on -Z so metallic rims wrap cleanly 360°.
            let back_dir = Vec3::new(0.0, 0.35, -0.94).normalize();
            let back = smoothstep(0.88, 0.97, d.dot(back_dir));
            col[0] += back * 2.4;
            col[1] += back * 2.6;
            col[2] += back * 3.0;

            clamp_hdr_rgb(col, IBL_MAX_HDR_VAL)
        }
        IblPreset::Sunset => {
            let horiz_len = (sun.x * sun.x + sun.z * sun.z).sqrt();
            let sunset_sun = if horiz_len > 1e-3 {
                Vec3::new(sun.x / horiz_len * 0.98, 0.19, sun.z / horiz_len * 0.98).normalize()
            } else {
                Vec3::new(0.62, 0.19, -0.76).normalize()
            };
            let zenith = [0.025, 0.030, 0.135];
            let mid_sky = [0.34, 0.115, 0.205];
            let horizon = [0.92, 0.42, 0.18];
            let nadir = [0.10, 0.045, 0.035];
            let sc = d.dot(sunset_sun).max(0.0);
            let glow = sc.powf(14.0) * 0.55 + sc.powf(64.0) * 1.4;
            let disc = smoothstep(0.9950, 0.9988, sc) * 9.0;
            let sun_fade = smoothstep(-0.08, 0.08, d.y);

            if d.y >= 0.0 {
                let low = lerp3(horizon, mid_sky, smoothstep(0.0, 0.28, d.y));
                let base = lerp3(low, zenith, smoothstep(0.22, 0.78, d.y));
                clamp_hdr_rgb(
                    [
                        base[0] + 1.0 * (glow + disc) * sun_fade,
                        base[1] + 0.50 * (glow + disc) * sun_fade,
                        base[2] + 0.18 * (glow + disc) * sun_fade,
                    ],
                    IBL_MAX_HDR_VAL,
                )
            } else {
                let g_mix = (-d.y).powf(0.45);
                let base = lerp3(horizon, nadir, g_mix);
                clamp_hdr_rgb(
                    [
                        base[0] + 1.0 * glow * sun_fade,
                        base[1] + 0.50 * glow * sun_fade,
                        base[2] + 0.18 * glow * sun_fade,
                    ],
                    IBL_MAX_HDR_VAL,
                )
            }
        }
        IblPreset::Night => {
            let zenith = [0.012, 0.020, 0.055];
            let horizon = [0.055, 0.085, 0.185];
            let nadir = [0.015, 0.019, 0.030];
            let moon_dir = Vec3::new(-0.42, 0.58, -0.70).normalize();

            let mc = d.dot(moon_dir).max(0.0);
            let halo = mc.powf(18.0) * 0.28;
            let moon_fade = smoothstep(-0.08, 0.08, d.y);
            if d.y >= 0.0 {
                let h_mix = (1.0 - d.y).powf(2.4);
                let mut col = lerp3(zenith, horizon, h_mix);

                let moon_disc = smoothstep(0.9970, 0.9990, mc) * 4.2;
                col[0] += (halo + moon_disc) * 0.78 * moon_fade;
                col[1] += (halo + moon_disc) * 0.86 * moon_fade;
                col[2] += (halo + moon_disc) * 1.00 * moon_fade;

                // Deterministic seam-free 3D grid stars projected on the unit sphere.
                if d.y > 0.08 {
                    let s = d * 68.0;
                    let ix = s.x.floor() as i32;
                    let iy = s.y.floor() as i32;
                    let iz = s.z.floor() as i32;
                    let h = hash_u32_3(ix, iy, iz);
                    if (h & 0xff) < 3 {
                        let fx = s.x - ix as f32 - ((h >> 8) & 0xff) as f32 / 255.0;
                        let fy = s.y - iy as f32 - ((h >> 16) & 0xff) as f32 / 255.0;
                        let fz = s.z - iz as f32 - ((h >> 24) & 0xff) as f32 / 255.0;
                        let dist2 = fx * fx + fy * fy + fz * fz;
                        if dist2 < 0.09 {
                            let mag = 0.8 + ((h >> 8) & 0x3f) as f32 / 63.0 * 1.1;
                            let tw =
                                smoothstep(0.09, 0.01, dist2) * mag * smoothstep(0.08, 0.25, d.y);
                            let warm = ((h >> 14) & 0xf) as f32 / 15.0;
                            col[0] += tw * (0.85 + 0.20 * warm);
                            col[1] += tw * (0.90 + 0.08 * warm);
                            col[2] += tw * (1.05 - 0.12 * warm);
                        }
                    }
                }
                clamp_hdr_rgb(col, IBL_MAX_HDR_VAL)
            } else {
                let mut col = lerp3(horizon, nadir, (-d.y).powf(0.55));
                col[0] += halo * 0.78 * moon_fade;
                col[1] += halo * 0.86 * moon_fade;
                col[2] += halo * 1.00 * moon_fade;
                clamp_hdr_rgb(col, IBL_MAX_HDR_VAL)
            }
        }
    }
}

/// CPU cubemap storing linear HDR RGB pixels in `[face][y * size + x]`.
#[derive(Debug, Clone)]
pub struct CpuCubemap {
    pub size: u32,
    pub faces: [Vec<[f32; 3]>; 6],
}

impl CpuCubemap {
    pub fn from_fn(size: u32, mut f: impl FnMut(Vec3) -> [f32; 3]) -> Self {
        let s = size.max(1);
        let faces = std::array::from_fn(|face| {
            let mut buf = Vec::with_capacity((s * s) as usize);
            for y in 0..s {
                let v = 2.0 * (y as f32 + 0.5) / s as f32 - 1.0;
                for x in 0..s {
                    let u = 2.0 * (x as f32 + 0.5) / s as f32 - 1.0;
                    buf.push(f(cube_face_dir(face, u, v)));
                }
            }
            buf
        });
        Self { size: s, faces }
    }

    /// Bilinearly samples the cubemap face corresponding to `dir`.
    pub fn sample(&self, dir: Vec3) -> [f32; 3] {
        let (face, u, v) = cube_dir_to_face_uv(dir);
        let s = self.size as f32;
        let max_i = (self.size - 1) as i32;
        let fx = ((u * 0.5 + 0.5) * s - 0.5).clamp(0.0, max_i as f32);
        let fy = ((v * 0.5 + 0.5) * s - 0.5).clamp(0.0, max_i as f32);
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let x1 = (x0 + 1).min(max_i);
        let y1 = (y0 + 1).min(max_i);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let stride = self.size as usize;
        let data = &self.faces[face];
        let c00 = data[y0 as usize * stride + x0 as usize];
        let c10 = data[y0 as usize * stride + x1 as usize];
        let c01 = data[y1 as usize * stride + x0 as usize];
        let c11 = data[y1 as usize * stride + x1 as usize];
        lerp3(lerp3(c00, c10, tx), lerp3(c01, c11, tx), ty)
    }

    pub(crate) fn to_rgba16f_face_bytes(&self, face: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.faces[face].len() * 8);
        for &rgb in &self.faces[face] {
            out.extend_from_slice(&pack_rgba16f(rgb, 1.0));
        }
        out
    }
}

fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xaaaa_aaaa) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xcccc_cccc) >> 2);
    bits = ((bits & 0x0f0f_0f0f) << 4) | ((bits & 0xf0f0_f0f0) >> 4);
    bits = ((bits & 0x00ff_00ff) << 8) | ((bits & 0xff00_ff00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

fn hammersley(i: u32, n: u32) -> (f32, f32) {
    (i as f32 / n as f32, radical_inverse_vdc(i))
}

fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let tangent = up.cross(n).normalize_or(Vec3::X);
    let bitangent = n.cross(tangent).normalize_or(Vec3::Y);
    (tangent, bitangent)
}

fn importance_sample_ggx(xi: (f32, f32), n: Vec3, roughness: f32) -> Vec3 {
    let a = (roughness * roughness).max(0.001);
    let phi = TAU * xi.0;
    let cos_theta = ((1.0 - xi.1) / (1.0 + (a * a - 1.0) * xi.1).max(1e-6))
        .clamp(0.0, 1.0)
        .sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let h_local = Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta);
    let (tangent, bitangent) = orthonormal_basis(n);
    (tangent * h_local.x + bitangent * h_local.y + n * h_local.z).normalize_or(n)
}

fn geometry_schlick_ggx_ibl(n_dot_v: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    n_dot_v / (n_dot_v * (1.0 - k) + k).max(1e-5)
}

fn geometry_smith_ibl(n: Vec3, v: Vec3, l: Vec3, roughness: f32) -> f32 {
    let ndotv = n.dot(v).max(0.0);
    let ndotl = n.dot(l).max(0.0);
    geometry_schlick_ggx_ibl(ndotv, roughness) * geometry_schlick_ggx_ibl(ndotl, roughness)
}

fn compute_brdf_lut_bytes() -> Vec<u8> {
    const SAMPLES: u32 = 64;
    let res = IBL_BRDF_LUT_RES;
    let mut out = Vec::with_capacity((res * res * 8) as usize);
    let n = Vec3::Z;

    for y in 0..res {
        let roughness = ((y as f32 + 0.5) / res as f32).clamp(0.02, 1.0);
        for x in 0..res {
            let n_dot_v = ((x as f32 + 0.5) / res as f32).clamp(0.001, 1.0);
            let v = Vec3::new((1.0 - n_dot_v * n_dot_v).max(0.0).sqrt(), 0.0, n_dot_v);

            let mut a_acc = 0.0_f32;
            let mut b_acc = 0.0_f32;
            for i in 0..SAMPLES {
                let xi = hammersley(i, SAMPLES);
                let h = importance_sample_ggx(xi, n, roughness);
                let l = (2.0 * v.dot(h) * h - v).normalize_or(Vec3::Z);
                let n_dot_l = l.z.max(0.0);
                if n_dot_l > 0.0 {
                    let n_dot_h = h.z.max(1e-5);
                    let v_dot_h = v.dot(h).max(0.0);
                    let g = geometry_smith_ibl(n, v, l, roughness);
                    let g_vis = (g * v_dot_h) / (n_dot_h * n_dot_v).max(1e-5);
                    let fc = (1.0 - v_dot_h).clamp(0.0, 1.0).powi(5);
                    a_acc += (1.0 - fc) * g_vis;
                    b_acc += fc * g_vis;
                }
            }
            let scale = (a_acc / SAMPLES as f32).clamp(0.0, 1.0);
            let bias = (b_acc / SAMPLES as f32).clamp(0.0, 1.0);
            out.extend_from_slice(&pack_rgba16f([scale, bias, 0.0], 1.0));
        }
    }
    out
}

pub(crate) fn convolve_irradiance(src: &CpuCubemap) -> CpuCubemap {
    const SAMPLES: u32 = 96;
    CpuCubemap::from_fn(IBL_IRRADIANCE_RES, |n| {
        let (tangent, bitangent) = orthonormal_basis(n);
        let mut acc = [0.0_f32; 3];
        for i in 0..SAMPLES {
            let (u1, u2) = hammersley(i, SAMPLES);
            let phi = TAU * u1;
            let cos_theta = u2.sqrt();
            let sin_theta = (1.0 - u2).max(0.0).sqrt();
            let dir = (tangent * (phi.cos() * sin_theta)
                + bitangent * (phi.sin() * sin_theta)
                + n * cos_theta)
                .normalize_or(n);
            let c = clamp_hdr_rgb(src.sample(dir), IBL_MAX_HDR_VAL);
            acc[0] += c[0];
            acc[1] += c[1];
            acc[2] += c[2];
        }
        let inv = 1.0 / SAMPLES as f32;
        clamp_hdr_rgb([acc[0] * inv, acc[1] * inv, acc[2] * inv], IBL_MAX_HDR_VAL)
    })
}

pub(crate) fn prefilter_mip(src: &CpuCubemap, mip_size: u32, roughness: f32) -> CpuCubemap {
    let samples: u32 = if mip_size <= 64 { 64 } else { 32 };
    CpuCubemap::from_fn(mip_size, |r| {
        let n = r;
        let v = r;
        let mut acc = [0.0_f32; 3];
        let mut total_w = 0.0_f32;
        for i in 0..samples {
            let xi = hammersley(i, samples);
            let h = importance_sample_ggx(xi, n, roughness);
            let l = (2.0 * v.dot(h) * h - v).normalize_or(n);
            let ndotl = n.dot(l).max(0.0);
            if ndotl > 0.0 {
                let c = clamp_hdr_rgb(src.sample(l), IBL_MAX_HDR_VAL);
                acc[0] += c[0] * ndotl;
                acc[1] += c[1] * ndotl;
                acc[2] += c[2] * ndotl;
                total_w += ndotl;
            }
        }
        if total_w > 1e-6 {
            let inv = 1.0 / total_w;
            clamp_hdr_rgb([acc[0] * inv, acc[1] * inv, acc[2] * inv], IBL_MAX_HDR_VAL)
        } else {
            clamp_hdr_rgb(src.sample(r), IBL_MAX_HDR_VAL)
        }
    })
}

fn preset_id(preset: IblPreset) -> u8 {
    match preset {
        IblPreset::ProceduralSky => 0,
        IblPreset::Studio => 1,
        IblPreset::Sunset => 2,
        IblPreset::Night => 3,
        IblPreset::Equirect => 4,
    }
}

fn clamp_pow2_res(res: u32) -> u32 {
    let clamped = res.clamp(IBL_MIN_RES, IBL_MAX_RES);
    if clamped.is_power_of_two() {
        clamped
    } else {
        clamped.next_power_of_two().min(IBL_MAX_RES)
    }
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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IblCacheKey {
    pub preset: u8,
    pub env_path: Option<String>,
    pub resolution: u32,
    pub sky_color_bits: [u32; 3],
    pub sun_dir_bits: [u32; 3],
    pub file_len: u64,
    pub file_mtime_secs: u64,
}

fn create_cube_texture(
    device: &wgpu::Device,
    label: &str,
    size: u32,
    mip_level_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_COLOR_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        base_mip_level: 0,
        mip_level_count: Some(mip_level_count),
        base_array_layer: 0,
        array_layer_count: Some(6),
        ..wgpu::TextureViewDescriptor::default()
    });
    (tex, view)
}

fn upload_cube_mip(queue: &wgpu::Queue, tex: &wgpu::Texture, mip: u32, cube: &CpuCubemap) {
    for face in 0..6u32 {
        let bytes = cube.to_rgba16f_face_bytes(face as usize);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: mip,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: face,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cube.size * 8),
                rows_per_image: Some(cube.size),
            },
            wgpu::Extent3d {
                width: cube.size,
                height: cube.size,
                depth_or_array_layers: 1,
            },
        );
    }
}

/// GPU IBL textures (`irradiance`, `prefilter` cubemaps + split-sum `brdf_lut` + filtering sampler).
pub struct IblResources {
    _irradiance_tex: wgpu::Texture,
    pub irradiance_view: wgpu::TextureView,
    _prefilter_tex: wgpu::Texture,
    pub prefilter_view: wgpu::TextureView,
    _brdf_lut_tex: wgpu::Texture,
    pub brdf_lut_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub generation: u64,
    cached_key: Option<IblCacheKey>,
}

impl IblResources {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let brdf_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ibl-brdf-lut"),
            size: wgpu::Extent3d {
                width: IBL_BRDF_LUT_RES,
                height: IBL_BRDF_LUT_RES,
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
        let brdf_bytes = compute_brdf_lut_bytes();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &brdf_lut_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &brdf_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(IBL_BRDF_LUT_RES * 8),
                rows_per_image: Some(IBL_BRDF_LUT_RES),
            },
            wgpu::Extent3d {
                width: IBL_BRDF_LUT_RES,
                height: IBL_BRDF_LUT_RES,
                depth_or_array_layers: 1,
            },
        );
        let brdf_lut_view = brdf_lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-ibl-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });

        // Tiny zeroed fallback cubemaps so @group(3) always has valid cube views even when IBL is off.
        let (irradiance_tex, irradiance_view) = create_cube_texture(
            device,
            "zulvox-ibl-irradiance-fallback",
            IBL_IRRADIANCE_RES,
            1,
        );
        let zero_irr = CpuCubemap::from_fn(IBL_IRRADIANCE_RES, |_| [0.0, 0.0, 0.0]);
        upload_cube_mip(queue, &irradiance_tex, 0, &zero_irr);

        let (prefilter_tex, prefilter_view) = create_cube_texture(
            device,
            "zulvox-ibl-prefilter-fallback",
            IBL_MIN_RES,
            IBL_MIP_COUNT,
        );
        for mip in 0..IBL_MIP_COUNT {
            let dim = (IBL_MIN_RES >> mip).max(1);
            let zero_mip = CpuCubemap::from_fn(dim, |_| [0.0, 0.0, 0.0]);
            upload_cube_mip(queue, &prefilter_tex, mip, &zero_mip);
        }

        Self {
            _irradiance_tex: irradiance_tex,
            irradiance_view,
            _prefilter_tex: prefilter_tex,
            prefilter_view,
            _brdf_lut_tex: brdf_lut_tex,
            brdf_lut_view,
            sampler,
            generation: 1,
            cached_key: None,
        }
    }

    pub fn invalidate(&mut self) {
        self.cached_key = None;
    }

    /// Invalidates cached IBL cubemaps if the cached equirectangular source path matches
    /// any normalized path in `targets`. Returns `true` if invalidated.
    pub fn invalidate_if_matching(&mut self, targets: &BTreeSet<String>) -> bool {
        let matches = self
            .cached_key
            .as_ref()
            .and_then(|k| k.env_path.as_deref())
            .is_some_and(|p| targets.contains(&crate::asset_cache::normalize_asset_source(p)));
        if matches {
            self.cached_key = None;
        }
        matches
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ensure_cubemap(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cfg: &IblConfig,
        sky_color: [f32; 3],
        sun_dir_to_sun: Vec3,
        project_root: Option<&Path>,
        assets: &BTreeMap<String, AssetDecl>,
    ) {
        let res = clamp_pow2_res(cfg.resolution);
        let sun = sun_dir_to_sun.normalize_or(DEFAULT_SUN_DIR_TO_SUN.normalize());

        let (resolved_rel, file_len, file_mtime_secs) = if cfg.preset == IblPreset::Equirect {
            let rel = cfg.environment_map.as_deref().map(|raw| {
                let resolved = assets.get(raw).map(|d| d.path.as_str()).unwrap_or(raw);
                crate::asset_cache::normalize_asset_source(resolved)
            });
            let (len, mtime) = rel
                .as_deref()
                .filter(|p| is_safe_relative_path(p))
                .and_then(|p| project_root.map(|r| r.join(p)))
                .and_then(|full| std::fs::metadata(full).ok())
                .map(|m| {
                    let secs = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    (m.len(), secs)
                })
                .unwrap_or((0, 0));
            (rel, len, mtime)
        } else {
            (None, 0, 0)
        };

        let key = IblCacheKey {
            preset: preset_id(cfg.preset),
            env_path: resolved_rel.clone(),
            resolution: res,
            sky_color_bits: if cfg.preset == IblPreset::ProceduralSky {
                [
                    sky_color[0].to_bits(),
                    sky_color[1].to_bits(),
                    sky_color[2].to_bits(),
                ]
            } else {
                [0, 0, 0]
            },
            sun_dir_bits: if matches!(cfg.preset, IblPreset::ProceduralSky | IblPreset::Sunset) {
                [sun.x.to_bits(), sun.y.to_bits(), sun.z.to_bits()]
            } else {
                [0, 0, 0]
            },
            file_len,
            file_mtime_secs,
        };

        if self.cached_key.as_ref() == Some(&key) {
            return;
        }

        let equirect = if cfg.preset == IblPreset::Equirect {
            load_equirect_from_disk(project_root, resolved_rel.as_deref())
        } else {
            None
        };

        let mip0 = if let Some(ref eq) = equirect {
            CpuCubemap::from_fn(res, |d| clamp_hdr_rgb(eq.sample(d), IBL_MAX_HDR_VAL))
        } else {
            if cfg.preset == IblPreset::Equirect {
                tracing::warn!(
                    env_map = ?cfg.environment_map,
                    "falling back to procedural_sky because equirectangular environment map could not be loaded"
                );
            }
            let proc_preset = if cfg.preset == IblPreset::Equirect {
                IblPreset::ProceduralSky
            } else {
                cfg.preset
            };
            CpuCubemap::from_fn(res, |d| eval_procedural_env(proc_preset, d, sky_color, sun))
        };

        let irradiance = convolve_irradiance(&mip0);
        let (irradiance_tex, irradiance_view) =
            create_cube_texture(device, "zulvox-ibl-irradiance", IBL_IRRADIANCE_RES, 1);
        upload_cube_mip(queue, &irradiance_tex, 0, &irradiance);

        let (prefilter_tex, prefilter_view) =
            create_cube_texture(device, "zulvox-ibl-prefilter", res, IBL_MIP_COUNT);
        upload_cube_mip(queue, &prefilter_tex, 0, &mip0);
        for mip in 1..IBL_MIP_COUNT {
            let dim = (res >> mip).max(1);
            let roughness = mip as f32 / (IBL_MIP_COUNT - 1) as f32;
            let filtered = prefilter_mip(&mip0, dim, roughness);
            upload_cube_mip(queue, &prefilter_tex, mip, &filtered);
        }

        self._irradiance_tex = irradiance_tex;
        self.irradiance_view = irradiance_view;
        self._prefilter_tex = prefilter_tex;
        self.prefilter_view = prefilter_view;
        self.generation += 1;
        self.cached_key = Some(key);
    }
}

fn load_equirect_from_disk(
    project_root: Option<&Path>,
    rel_path: Option<&str>,
) -> Option<EquirectImage> {
    let rel = rel_path?;
    if !is_safe_relative_path(rel) {
        tracing::warn!(
            path = rel,
            "IBL environment map path is not project-relative"
        );
        return None;
    }
    let root = project_root?;
    let full = root.join(rel);
    let bytes = std::fs::read(&full).ok()?;
    let is_hdr = rel.to_ascii_lowercase().ends_with(".hdr")
        || bytes.starts_with(b"#?RADIANCE")
        || bytes.starts_with(b"#?RGBE");
    let decoded = if is_hdr {
        decode_hdr_rgbe(&bytes)
    } else {
        decode_ldr_equirect(&bytes)
    };
    match decoded {
        Ok(img) => Some(img),
        Err(err) => {
            tracing::warn!(path = rel, %err, "failed to decode IBL environment map");
            None
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SkyboxUniforms {
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub ibl_params: [f32; 4],
    pub fog_color_density: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SkyboxUniforms>() == 112);

const SKYBOX_SHADER_WGSL: &str = r#"
struct SkyboxUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    ibl_params: vec4<f32>,
    fog_color_density: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> sky: SkyboxUniforms;
@group(0) @binding(1)
var t_sky: texture_cube<f32>;
@group(0) @binding(2)
var s_sky: sampler;

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

struct SkyHdrOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_rough: vec4<f32>,
}

@vertex
fn vs_skybox(@builtin(vertex_index) idx: u32) -> SkyOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let pos = positions[idx];
    var out: SkyOut;
    out.clip_pos = vec4<f32>(pos, 0.999999, 1.0);
    out.ndc = pos;
    return out;
}

fn rotate_ibl_dir(d: vec3<f32>) -> vec3<f32> {
    let c = sky.ibl_params.z;
    let s = sky.ibl_params.w;
    return vec3<f32>(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_sky(ndc: vec2<f32>) -> vec3<f32> {
    let p_near = sky.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let p_far = sky.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let near_w = select(1.0, 1.0 / p_near.w, abs(p_near.w) > 1e-6);
    let far_w = select(1.0, 1.0 / p_far.w, abs(p_far.w) > 1e-6);
    let raw_dir = normalize(p_far.xyz * far_w - p_near.xyz * near_w);
    let rot_dir = rotate_ibl_dir(raw_dir);
    var col = textureSampleLevel(t_sky, s_sky, rot_dir, 0.0).rgb * max(sky.ibl_params.x, 0.0);

    let fog_density = sky.fog_color_density.w;
    if (fog_density > 0.0) {
        let horizon_t = exp(-abs(raw_dir.y) * 6.0);
        let fog_mix = clamp((1.0 - exp(-fog_density * 35.0)) * horizon_t, 0.0, 0.85);
        col = mix(col, sky.fog_color_density.rgb, fog_mix);
    }
    return col;
}

@fragment
fn fs_skybox_hdr(in: SkyOut) -> SkyHdrOut {
    var out: SkyHdrOut;
    out.color = vec4<f32>(sample_sky(in.ndc), 1.0);
    // Pipeline write_mask is empty for target 1, preserving cleared g_normal_rough.b == -1.0.
    out.normal_rough = vec4<f32>(0.0, 0.0, -1.0, 0.0);
    return out;
}

@fragment
fn fs_skybox(in: SkyOut) -> @location(0) vec4<f32> {
    return vec4<f32>(aces_tonemap(sample_sky(in.ndc)), 1.0);
}
"#;

/// Fullscreen live HDR skybox pass sampling `t_ibl_prefilter` mip `0.0`.
pub struct SkyboxPass {
    uniform_buf: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    cached_bg: Option<(u64, wgpu::BindGroup)>,
}

impl SkyboxPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("zulvox-skybox-ubo"),
            contents: bytemuck::bytes_of(&SkyboxUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-skybox-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<SkyboxUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-skybox-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-skybox-shader"),
            source: wgpu::ShaderSource::Wgsl(SKYBOX_SHADER_WGSL.into()),
        });
        Self {
            uniform_buf,
            bgl,
            layout,
            shader,
            pipelines: HashMap::new(),
            cached_bg: None,
        }
    }

    pub fn ensure_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let is_hdr_mrt = format == HDR_COLOR_FORMAT;
        let entry = if is_hdr_mrt {
            "fs_skybox_hdr"
        } else {
            "fs_skybox"
        };
        let single_targets = [Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let mrt_targets = [
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: HDR_COLOR_FORMAT,
                blend: None,
                // Preserve cleared g_normal_rough.b == -1.0 on sky pixels.
                write_mask: wgpu::ColorWrites::empty(),
            }),
        ];
        let targets: &[Option<wgpu::ColorTargetState>] = if is_hdr_mrt {
            &mrt_targets
        } else {
            &single_targets
        };
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-skybox-pipeline"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_skybox"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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
                module: &self.shader,
                entry_point: Some(entry),
                targets,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(format, pipe);
    }

    pub fn ensure_bind_group(&mut self, device: &wgpu::Device, ibl: &IblResources) {
        if self
            .cached_bg
            .as_ref()
            .is_some_and(|(gen_id, _)| *gen_id == ibl.generation)
        {
            return;
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-skybox-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ibl.prefilter_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&ibl.sampler),
                },
            ],
        });
        self.cached_bg = Some((ibl.generation, bg));
    }

    pub fn upload_uniforms(
        &self,
        queue: &wgpu::Queue,
        view_proj: Mat4,
        camera_pos: [f32; 3],
        ibl_params: [f32; 4],
        fog_color_density: [f32; 4],
    ) {
        let uniforms = SkyboxUniforms {
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos: [camera_pos[0], camera_pos[1], camera_pos[2], 1.0],
            ibl_params,
            fog_color_density,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, format: wgpu::TextureFormat) {
        let Some(pipe) = self.pipelines.get(&format) else {
            return;
        };
        let Some((_, ref bg)) = self.cached_bg else {
            return;
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as i32;
        let mant = (h & 0x03ff) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = -14i32;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03ff;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7f80_0000 | (mant << 13)
        } else {
            sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    #[test]
    fn f32_to_f16_handles_special_and_subnormal_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-1.0), 0xbc00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(65_504.0), 0x7bff);
        assert_eq!(f32_to_f16(-65_504.0), 0xfbff);
        assert_eq!(f32_to_f16(f32::NAN), 0x0000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7bff);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfbff);
        assert_eq!(f32_to_f16(100_000.0), 0x7bff);

        // Smallest positive f16 subnormal (2^-24).
        let min_sub = 2.0_f32.powi(-24);
        let h_sub = f32_to_f16(min_sub);
        assert_eq!(h_sub, 0x0001);
        assert!((f16_to_f32(h_sub) - min_sub).abs() < 1e-9);

        // Mid subnormal round-trip.
        let mid_sub = 2.0_f32.powi(-15) * 0.5;
        let h_mid = f32_to_f16(mid_sub);
        assert!((f16_to_f32(h_mid) - mid_sub).abs() < 1e-7);

        // Values below 2^-24 flush cleanly to +0.0.
        assert_eq!(f32_to_f16(2.0_f32.powi(-30)), 0x0000);
    }

    #[test]
    fn all_twelve_cubemap_face_edges_match_directionally() {
        type EdgePair = ((usize, f32, f32), (usize, f32, f32), &'static str);
        let samples = [-0.75_f32, -0.25, 0.0, 0.25, 0.75];
        for &t in &samples {
            let edges: [EdgePair; 12] = [
                ((0, 1.0, t), (5, -1.0, t), "+X.right == -Z.left"),
                ((0, -1.0, t), (4, 1.0, t), "+X.left == +Z.right"),
                ((0, t, -1.0), (2, 1.0, -t), "+X.top == +Y.right"),
                ((0, t, 1.0), (3, 1.0, t), "+X.bottom == -Y.right"),
                ((1, 1.0, t), (4, -1.0, t), "-X.right == +Z.left"),
                ((1, -1.0, t), (5, 1.0, t), "-X.left == -Z.right"),
                ((1, t, -1.0), (2, -1.0, t), "-X.top == +Y.left"),
                ((1, t, 1.0), (3, -1.0, -t), "-X.bottom == -Y.left"),
                ((4, t, -1.0), (2, t, 1.0), "+Z.top == +Y.bottom"),
                ((4, t, 1.0), (3, t, -1.0), "+Z.bottom == -Y.top"),
                ((5, t, -1.0), (2, -t, -1.0), "-Z.top == +Y.top"),
                ((5, t, 1.0), (3, -t, 1.0), "-Z.bottom == -Y.bottom"),
            ];
            for (a, b, label) in edges {
                let da = cube_face_dir(a.0, a.1, a.2);
                let db = cube_face_dir(b.0, b.1, b.2);
                let dist = (da - db).length();
                assert!(
                    dist < 1e-5,
                    "cubemap seam mismatch ({label}) at t={t}: {da:?} vs {db:?} (dist={dist})"
                );
            }
        }

        // Verify cube_dir_to_face_uv round-trips interior directions on all 6 faces.
        for face in 0..6usize {
            for &u in &[-0.6_f32, 0.0, 0.6] {
                for &v in &[-0.6_f32, 0.0, 0.6] {
                    let d = cube_face_dir(face, u, v);
                    let (rf, ru, rv) = cube_dir_to_face_uv(d);
                    assert_eq!(rf, face, "round-trip face mismatch for ({face}, {u}, {v})");
                    assert!((ru - u).abs() < 1e-5);
                    assert!((rv - v).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn hdr_rgbe_decoder_reads_uncompressed_and_rle_scanlines() {
        // 1. Uncompressed 4x2 HDR (width < 8 guarantees uncompressed branch).
        let mut raw = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n".to_vec();
        // Row 0: ~1.0 red; Row 1: ~2.0 blue. (128, 0, 0, 129) = 1.0; (0, 0, 128, 130) = 2.0.
        for _ in 0..4 {
            raw.extend_from_slice(&[128, 0, 0, 129]);
        }
        for _ in 0..4 {
            raw.extend_from_slice(&[0, 0, 128, 130]);
        }
        let img = decode_hdr_rgbe(&raw).expect("decode uncompressed hdr");
        assert_eq!((img.width, img.height), (4, 2));
        assert!((img.pixels[0][0] - 1.0).abs() < 0.02);
        assert!(img.pixels[0][1] < 1e-4 && img.pixels[0][2] < 1e-4);
        assert!((img.pixels[4][2] - 2.0).abs() < 0.04);

        // 2. New-style RLE 10x2 HDR (`2 2 0 10`).
        let mut rle = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 10\n".to_vec();
        // Row 0: all pixels (0, 128, 0, 130) = (0.0, 2.0, 0.0)
        rle.extend_from_slice(&[2, 2, 0, 10]);
        rle.extend_from_slice(&[128 + 10, 0]); // R
        rle.extend_from_slice(&[128 + 10, 128]); // G
        rle.extend_from_slice(&[128 + 10, 0]); // B
        rle.extend_from_slice(&[128 + 10, 130]); // E
        // Row 1: 4 literal + 6 run per channel, value (128, 64, 0, 129) = (1.0, 0.5, 0.0)
        rle.extend_from_slice(&[2, 2, 0, 10]);
        rle.extend_from_slice(&[4, 128, 128, 128, 128, 128 + 6, 128]); // R
        rle.extend_from_slice(&[4, 64, 64, 64, 64, 128 + 6, 64]); // G
        rle.extend_from_slice(&[128 + 10, 0]); // B
        rle.extend_from_slice(&[128 + 10, 129]); // E

        let img_rle = decode_hdr_rgbe(&rle).expect("decode rle hdr");
        assert_eq!((img_rle.width, img_rle.height), (10, 2));
        for x in 0..10 {
            let p0 = img_rle.pixels[x];
            assert!(p0[0] < 1e-4 && (p0[1] - 2.0).abs() < 0.04 && p0[2] < 1e-4);
            let p1 = img_rle.pixels[10 + x];
            assert!((p1[0] - 1.0).abs() < 0.02 && (p1[1] - 0.5).abs() < 0.02 && p1[2] < 1e-4);
        }
    }
}
