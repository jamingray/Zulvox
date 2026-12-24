//! Pure-Rust KTX2 container parser/encoder with RGBA8 + BC7 Mode-6 mipmap support
//! and CPU fallback decoding (`v2.5.0`, `GAP-P1`).

use std::path::Path;

/// Khronos KTX2 v2 12-byte magic identifier.
pub const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

// Vulkan VkFormat enum values used inside KTX2 headers.
const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
const VK_FORMAT_BC7_UNORM_BLOCK: u32 = 145;
const VK_FORMAT_BC7_SRGB_BLOCK: u32 = 146;
const VK_FORMAT_ASTC_4X4_UNORM_BLOCK: u32 = 157;
const VK_FORMAT_ASTC_4X4_SRGB_BLOCK: u32 = 158;

/// Standard 4-bit BC7 interpolation weights (Khronos Data Format Spec §19.1.5).
const BC7_WEIGHTS_4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// Supported KTX2 texture pixel/block formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ktx2Format {
    Rgba8Srgb,
    Rgba8Unorm,
    Bc7Srgb,
    Bc7Unorm,
    Astc4x4Srgb,
    Astc4x4Unorm,
}

impl Ktx2Format {
    pub fn vk_format(self) -> u32 {
        match self {
            Self::Rgba8Unorm => VK_FORMAT_R8G8B8A8_UNORM,
            Self::Rgba8Srgb => VK_FORMAT_R8G8B8A8_SRGB,
            Self::Bc7Unorm => VK_FORMAT_BC7_UNORM_BLOCK,
            Self::Bc7Srgb => VK_FORMAT_BC7_SRGB_BLOCK,
            Self::Astc4x4Unorm => VK_FORMAT_ASTC_4X4_UNORM_BLOCK,
            Self::Astc4x4Srgb => VK_FORMAT_ASTC_4X4_SRGB_BLOCK,
        }
    }

    pub fn from_vk_format(vk: u32) -> Result<Self, String> {
        match vk {
            VK_FORMAT_R8G8B8A8_UNORM => Ok(Self::Rgba8Unorm),
            VK_FORMAT_R8G8B8A8_SRGB => Ok(Self::Rgba8Srgb),
            VK_FORMAT_BC7_UNORM_BLOCK => Ok(Self::Bc7Unorm),
            VK_FORMAT_BC7_SRGB_BLOCK => Ok(Self::Bc7Srgb),
            VK_FORMAT_ASTC_4X4_UNORM_BLOCK => Ok(Self::Astc4x4Unorm),
            VK_FORMAT_ASTC_4X4_SRGB_BLOCK => Ok(Self::Astc4x4Srgb),
            other => Err(format!("unsupported KTX2 vkFormat {other}")),
        }
    }

    pub fn is_srgb(self) -> bool {
        matches!(self, Self::Rgba8Srgb | Self::Bc7Srgb | Self::Astc4x4Srgb)
    }

    pub fn is_bc7(self) -> bool {
        matches!(self, Self::Bc7Srgb | Self::Bc7Unorm)
    }

    pub fn is_astc(self) -> bool {
        matches!(self, Self::Astc4x4Srgb | Self::Astc4x4Unorm)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rgba8Srgb => "RGBA8_SRGB",
            Self::Rgba8Unorm => "RGBA8_UNORM",
            Self::Bc7Srgb => "BC7_SRGB",
            Self::Bc7Unorm => "BC7_UNORM",
            Self::Astc4x4Srgb => "ASTC_4X4_SRGB",
            Self::Astc4x4Unorm => "ASTC_4X4_UNORM",
        }
    }

    pub fn to_wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rgba8Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            Self::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
            Self::Bc7Srgb => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
            Self::Bc7Unorm => wgpu::TextureFormat::Bc7RgbaUnorm,
            Self::Astc4x4Srgb => wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::UnormSrgb,
            },
            Self::Astc4x4Unorm => wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::Unorm,
            },
        }
    }
}

/// Single mip level inside a parsed [`Ktx2Image`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ktx2Level {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Parsed KTX2 2D mipmapped texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ktx2Image {
    pub width: u32,
    pub height: u32,
    pub format: Ktx2Format,
    pub levels: Vec<Ktx2Level>,
}

/// Returns `true` when `bytes` begins with the 12-byte KTX2 magic identifier.
pub fn is_ktx2_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && bytes[..12] == KTX2_MAGIC
}

/// Returns `true` when `path` has a `.ktx2` extension (case-insensitive).
pub fn is_ktx2_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ktx2"))
}

/// Parses an uncompressed (`supercompressionScheme == 0`) 2D KTX2 image.
pub fn parse_ktx2(bytes: &[u8]) -> Result<Ktx2Image, String> {
    if bytes.len() < 80 {
        return Err(format!("KTX2 file too small ({} bytes < 80)", bytes.len()));
    }
    if bytes[..12] != KTX2_MAGIC {
        return Err("missing KTX2 v2 magic header".to_string());
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ])
    };

    let vk_format = read_u32(12);
    let format = Ktx2Format::from_vk_format(vk_format)?;
    let width = read_u32(20);
    let height = read_u32(24);
    let depth = read_u32(28);
    let layer_count = read_u32(32);
    let face_count = read_u32(36);
    let level_count = read_u32(40).max(1);
    let supercompression = read_u32(44);

    if width == 0 || height == 0 {
        return Err("KTX2 dimensions must be non-zero".to_string());
    }
    if depth > 1 || layer_count > 1 || face_count > 1 {
        return Err("only 2D single-layer single-face KTX2 textures are supported".to_string());
    }
    if supercompression != 0 {
        return Err(format!(
            "unsupported KTX2 supercompressionScheme {supercompression} (expected 0)"
        ));
    }

    let level_index_end = 80usize
        .checked_add((level_count as usize) * 24)
        .ok_or_else(|| "KTX2 level index overflow".to_string())?;
    if bytes.len() < level_index_end {
        return Err("KTX2 truncated inside level index table".to_string());
    }

    let mut levels = Vec::with_capacity(level_count as usize);
    for i in 0..level_count {
        let off = 80 + (i as usize) * 24;
        let byte_offset = read_u64(off) as usize;
        let byte_length = read_u64(off + 8) as usize;
        let end = byte_offset
            .checked_add(byte_length)
            .ok_or_else(|| format!("KTX2 mip {i} byte range overflow"))?;
        if end > bytes.len() {
            return Err(format!(
                "KTX2 mip {i} exceeds file length ({end} > {})",
                bytes.len()
            ));
        }
        let lw = (width >> i).max(1);
        let lh = (height >> i).max(1);
        levels.push(Ktx2Level {
            width: lw,
            height: lh,
            data: bytes[byte_offset..end].to_vec(),
        });
    }

    Ok(Ktx2Image {
        width,
        height,
        format,
        levels,
    })
}

fn build_ktx2_bytes(format: Ktx2Format, width: u32, height: u32, levels: &[Vec<u8>]) -> Vec<u8> {
    let level_count = levels.len() as u32;
    let index_len = (levels.len()) * 24;
    // Minimal header (80) + level index (24 * N); store mip levels smallest->largest or largest->smallest.
    let mut header = Vec::with_capacity(80 + index_len);
    header.extend_from_slice(&KTX2_MAGIC);
    let type_size = if matches!(format, Ktx2Format::Rgba8Srgb | Ktx2Format::Rgba8Unorm) {
        1u32
    } else {
        1u32
    };
    let header_u32s = [
        format.vk_format(),
        type_size,
        width,
        height,
        0u32, // pixelDepth
        0u32, // layerCount
        1u32, // faceCount
        level_count,
        0u32, // supercompressionScheme
        0u32, // dfdByteOffset
        0u32, // dfdByteLength
        0u32, // kvdByteOffset
        0u32, // kvdByteLength
    ];
    for v in header_u32s {
        header.extend_from_slice(&v.to_le_bytes());
    }
    // sgdByteOffset (u64) + sgdByteLength (u64)
    header.extend_from_slice(&0u64.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    debug_assert_eq!(header.len(), 80);

    let data_start = 80 + index_len;
    let mut cur_offset = data_start as u64;
    // Align each level to 16 bytes for clean GPU block copies.
    let mut payload = Vec::new();
    for data in levels {
        while !(data_start + payload.len()).is_multiple_of(16) {
            payload.push(0);
            cur_offset += 1;
        }
        let len = data.len() as u64;
        header.extend_from_slice(&cur_offset.to_le_bytes());
        header.extend_from_slice(&len.to_le_bytes());
        header.extend_from_slice(&len.to_le_bytes());
        payload.extend_from_slice(data);
        cur_offset += len;
    }

    header.extend_from_slice(&payload);
    header
}

fn downsample_box_rgba8(src_w: u32, src_h: u32, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let dst_w = (src_w / 2).max(1);
    let dst_h = (src_h / 2).max(1);
    let mut dst = vec![0u8; (dst_w * dst_h * 4) as usize];
    for y in 0..dst_h {
        for x in 0..dst_w {
            let mut sum = [0u32; 4];
            let mut count = 0u32;
            for oy in 0..2 {
                let sy = (y * 2 + oy).min(src_h - 1);
                for ox in 0..2 {
                    let sx = (x * 2 + ox).min(src_w - 1);
                    let idx = ((sy * src_w + sx) * 4) as usize;
                    for c in 0..4 {
                        sum[c] += u32::from(src[idx + c]);
                    }
                    count += 1;
                }
            }
            let out = ((y * dst_w + x) * 4) as usize;
            for c in 0..4 {
                dst[out + c] = ((sum[c] + count / 2) / count).min(255) as u8;
            }
        }
    }
    (dst_w, dst_h, dst)
}

/// Encodes an RGBA8 texture into a mipmapped KTX2 container (`RGBA8_SRGB` or `RGBA8_UNORM`).
pub fn encode_ktx2_rgba_mipmapped(width: u32, height: u32, rgba: &[u8], srgb: bool) -> Vec<u8> {
    let format = if srgb {
        Ktx2Format::Rgba8Srgb
    } else {
        Ktx2Format::Rgba8Unorm
    };
    let mut levels = Vec::new();
    let mut cw = width.max(1);
    let mut ch = height.max(1);
    let mut cur = rgba.to_vec();
    cur.resize((cw * ch * 4) as usize, 255);
    loop {
        levels.push(cur.clone());
        if cw == 1 && ch == 1 {
            break;
        }
        let (nw, nh, next) = downsample_box_rgba8(cw, ch, &cur);
        cw = nw;
        ch = nh;
        cur = next;
    }
    build_ktx2_bytes(format, width.max(1), height.max(1), &levels)
}

struct BitWriter {
    bits: [u8; 16],
    pos: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bits: [0u8; 16],
            pos: 0,
        }
    }

    fn write(&mut self, value: u32, count: usize) {
        for i in 0..count {
            let bit = ((value >> i) & 1) as u8;
            if bit != 0 {
                let byte_idx = self.pos / 8;
                let bit_idx = self.pos % 8;
                self.bits[byte_idx] |= 1 << bit_idx;
            }
            self.pos += 1;
        }
    }
}

struct BitReader<'a> {
    bits: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(bits: &'a [u8]) -> Self {
        Self { bits, pos: 0 }
    }

    fn read(&mut self, count: usize) -> u32 {
        let mut out = 0u32;
        for i in 0..count {
            let byte_idx = self.pos / 8;
            let bit_idx = self.pos % 8;
            if byte_idx < self.bits.len() && ((self.bits[byte_idx] >> bit_idx) & 1) != 0 {
                out |= 1 << i;
            }
            self.pos += 1;
        }
        out
    }
}

fn encode_bc7_mode6_block(texels: &[[u8; 4]; 16]) -> [u8; 16] {
    // Find min/max endpoints per channel for simple, fast, high-quality Mode-6 compression.
    let mut cmin = [255i32; 4];
    let mut cmax = [0i32; 4];
    for t in texels {
        for c in 0..4 {
            let v = i32::from(t[c]);
            cmin[c] = cmin[c].min(v);
            cmax[c] = cmax[c].max(v);
        }
    }

    // Refine endpoints using principal diagonal orientation (matches min/max corners for most blocks).
    let mut e0 = [cmin[0] as u8, cmin[1] as u8, cmin[2] as u8, cmin[3] as u8];
    let mut e1 = [cmax[0] as u8, cmax[1] as u8, cmax[2] as u8, cmax[3] as u8];

    // Pick diagonal sign along each channel relative to luminance axis.
    let mut cov = [0.0f32; 4];
    let mean = [
        texels.iter().map(|t| f32::from(t[0])).sum::<f32>() / 16.0,
        texels.iter().map(|t| f32::from(t[1])).sum::<f32>() / 16.0,
        texels.iter().map(|t| f32::from(t[2])).sum::<f32>() / 16.0,
        texels.iter().map(|t| f32::from(t[3])).sum::<f32>() / 16.0,
    ];
    for t in texels {
        let l =
            (f32::from(t[0]) - mean[0]) + (f32::from(t[1]) - mean[1]) + (f32::from(t[2]) - mean[2]);
        for c in 0..4 {
            cov[c] += (f32::from(t[c]) - mean[c]) * l;
        }
    }
    for c in 0..4 {
        if cov[c] < 0.0 {
            std::mem::swap(&mut e0[c], &mut e1[c]);
        }
    }

    // Choose P-bits as LSB averages across channels so quantized 7-bit+P endpoints stay close.
    let p0 = ((e0.iter().map(|&v| u32::from(v & 1)).sum::<u32>() + 2) / 4).min(1) as u8;
    let p1 = ((e1.iter().map(|&v| u32::from(v & 1)).sum::<u32>() + 2) / 4).min(1) as u8;

    let mut q0 = [0u8; 4];
    let mut q1 = [0u8; 4];
    for c in 0..4 {
        q0[c] = e0[c] >> 1;
        q1[c] = e1[c] >> 1;
    }

    let full = |q: &[u8; 4], p: u8| -> [i32; 4] {
        [
            i32::from((q[0] << 1) | p),
            i32::from((q[1] << 1) | p),
            i32::from((q[2] << 1) | p),
            i32::from((q[3] << 1) | p),
        ]
    };

    let mut f0 = full(&q0, p0);
    let mut f1 = full(&q1, p1);
    let mut indices = [0u8; 16];
    for (ti, t) in texels.iter().enumerate() {
        let mut best_idx = 0u8;
        let mut best_err = i64::MAX;
        for (wi, &w) in BC7_WEIGHTS_4.iter().enumerate() {
            let iw = 64 - w as i32;
            let w_i = w as i32;
            let mut err = 0i64;
            for c in 0..4 {
                let pred = (iw * f0[c] + w_i * f1[c] + 32) >> 6;
                let d = i64::from(t[c]) - i64::from(pred);
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_idx = wi as u8;
            }
        }
        indices[ti] = best_idx;
    }

    // BC7 Mode 6 anchor index at texel 0 has only 3 bits (0..=7). Swap endpoints if needed.
    let mut final_p0 = p0;
    let mut final_p1 = p1;
    if indices[0] >= 8 {
        std::mem::swap(&mut q0, &mut q1);
        std::mem::swap(&mut final_p0, &mut final_p1);
        std::mem::swap(&mut f0, &mut f1);
        let _ = (f0, f1);
        for idx in &mut indices {
            *idx = 15 - *idx;
        }
    }

    let mut bw = BitWriter::new();
    bw.write(0b100_0000, 7); // Mode 6
    bw.write(u32::from(q0[0]), 7);
    bw.write(u32::from(q1[0]), 7);
    bw.write(u32::from(q0[1]), 7);
    bw.write(u32::from(q1[1]), 7);
    bw.write(u32::from(q0[2]), 7);
    bw.write(u32::from(q1[2]), 7);
    bw.write(u32::from(q0[3]), 7);
    bw.write(u32::from(q1[3]), 7);
    bw.write(u32::from(final_p0), 1);
    bw.write(u32::from(final_p1), 1);
    bw.write(u32::from(indices[0]), 3); // anchor texel 0
    for &idx in &indices[1..] {
        bw.write(u32::from(idx), 4);
    }
    debug_assert_eq!(bw.pos, 128);
    bw.bits
}

fn encode_bc7_level(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let bx = width.div_ceil(4);
    let by = height.div_ceil(4);
    let mut out = Vec::with_capacity((bx * by * 16) as usize);
    for block_y in 0..by {
        for block_x in 0..bx {
            let mut texels = [[0u8; 4]; 16];
            for ly in 0..4 {
                let sy = (block_y * 4 + ly).min(height - 1);
                for lx in 0..4 {
                    let sx = (block_x * 4 + lx).min(width - 1);
                    let src = ((sy * width + sx) * 4) as usize;
                    texels[(ly * 4 + lx) as usize] =
                        [rgba[src], rgba[src + 1], rgba[src + 2], rgba[src + 3]];
                }
            }
            out.extend_from_slice(&encode_bc7_mode6_block(&texels));
        }
    }
    out
}

/// Encodes an RGBA8 texture into a mipmapped BC7 Mode-6 KTX2 container.
///
/// Stops mip generation once either dimension falls below 4 so every level is strictly
/// 4×4 block-aligned for DX12/Vulkan/Metal/wgpu `queue.write_texture`.
pub fn encode_ktx2_bc7_mipmapped(width: u32, height: u32, rgba: &[u8], srgb: bool) -> Vec<u8> {
    let format = if srgb {
        Ktx2Format::Bc7Srgb
    } else {
        Ktx2Format::Bc7Unorm
    };
    let base_w = width.max(4);
    let base_h = height.max(4);
    // Pad base image to multiple of 4 if needed for clean wgpu block uploads.
    let aligned_w = base_w.div_ceil(4) * 4;
    let aligned_h = base_h.div_ceil(4) * 4;
    let mut cur = vec![255u8; (aligned_w * aligned_h * 4) as usize];
    for y in 0..aligned_h {
        let sy = y.min(height.saturating_sub(1));
        for x in 0..aligned_w {
            let sx = x.min(width.saturating_sub(1));
            let src = ((sy * width.max(1) + sx) * 4) as usize;
            let dst = ((y * aligned_w + x) * 4) as usize;
            if src + 4 <= rgba.len() {
                cur[dst..dst + 4].copy_from_slice(&rgba[src..src + 4]);
            }
        }
    }

    let mut levels = Vec::new();
    let mut cw = aligned_w;
    let mut ch = aligned_h;
    loop {
        levels.push(encode_bc7_level(cw, ch, &cur));
        if cw < 8 || ch < 8 || !(cw / 2).is_multiple_of(4) || !(ch / 2).is_multiple_of(4) {
            break;
        }
        let (nw, nh, next) = downsample_box_rgba8(cw, ch, &cur);
        cw = nw;
        ch = nh;
        cur = next;
    }
    build_ktx2_bytes(format, aligned_w, aligned_h, &levels)
}

/// CPU fallback decoder for BC7 Mode-6 blocks into tightly packed RGBA8 pixels.
pub fn decode_bc7_mode6_to_rgba(width: u32, height: u32, blocks: &[u8]) -> Vec<u8> {
    let bx = width.div_ceil(4);
    let by = height.div_ceil(4);
    let mut out = vec![0u8; (width * height * 4) as usize];
    for block_y in 0..by {
        for block_x in 0..bx {
            let blk_idx = ((block_y * bx + block_x) * 16) as usize;
            if blk_idx + 16 > blocks.len() {
                continue;
            }
            let blk = &blocks[blk_idx..blk_idx + 16];
            let mut br = BitReader::new(blk);
            let mode = br.read(7);
            let decoded = if mode == 0b100_0000 {
                let r0 = br.read(7);
                let r1 = br.read(7);
                let g0 = br.read(7);
                let g1 = br.read(7);
                let b0 = br.read(7);
                let b1 = br.read(7);
                let a0 = br.read(7);
                let a1 = br.read(7);
                let p0 = br.read(1);
                let p1 = br.read(1);
                let e0 = [
                    (r0 << 1) | p0,
                    (g0 << 1) | p0,
                    (b0 << 1) | p0,
                    (a0 << 1) | p0,
                ];
                let e1 = [
                    (r1 << 1) | p1,
                    (g1 << 1) | p1,
                    (b1 << 1) | p1,
                    (a1 << 1) | p1,
                ];
                let mut px = [[0u8; 4]; 16];
                for (i, slot) in px.iter_mut().enumerate() {
                    let idx = if i == 0 { br.read(3) } else { br.read(4) } as usize;
                    let w = BC7_WEIGHTS_4[idx.min(15)];
                    let iw = 64 - w;
                    for c in 0..4 {
                        slot[c] = (((iw * e0[c] + w * e1[c] + 32) >> 6).min(255)) as u8;
                    }
                }
                px
            } else {
                // Non-mode-6 block fallback: neutral gray.
                [[128, 128, 128, 255]; 16]
            };

            for ly in 0..4 {
                let dy = block_y * 4 + ly;
                if dy >= height {
                    continue;
                }
                for lx in 0..4 {
                    let dx = block_x * 4 + lx;
                    if dx >= width {
                        continue;
                    }
                    let dst = ((dy * width + dx) * 4) as usize;
                    out[dst..dst + 4].copy_from_slice(&decoded[(ly * 4 + lx) as usize]);
                }
            }
        }
    }
    out
}

/// Summary returned by [`pack_ktx2_file`].
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Ktx2PackReport {
    pub src: String,
    pub out: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub mip_levels: usize,
    pub bytes: usize,
}

/// Reads an image file (PNG/JPEG/etc.), encodes a mipmapped KTX2 file (BC7 Mode-6 when `bc7` is
/// `true`, otherwise RGBA8), writes it to `dst`, and returns encoding statistics.
pub fn pack_ktx2_file(
    src: &Path,
    dst: &Path,
    bc7: bool,
    srgb: bool,
) -> Result<Ktx2PackReport, String> {
    let raw = std::fs::read(src).map_err(|e| format!("failed to read {}: {e}", src.display()))?;
    let rgba = image::load_from_memory(&raw)
        .map_err(|e| format!("failed to decode {}: {e}", src.display()))?
        .to_rgba8();
    let (w, h) = rgba.dimensions();
    let bytes = if bc7 {
        encode_ktx2_bc7_mipmapped(w, h, rgba.as_raw(), srgb)
    } else {
        encode_ktx2_rgba_mipmapped(w, h, rgba.as_raw(), srgb)
    };
    let parsed = parse_ktx2(&bytes)?;
    if let Some(parent) = dst.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    std::fs::write(dst, &bytes).map_err(|e| format!("failed to write {}: {e}", dst.display()))?;
    Ok(Ktx2PackReport {
        src: src.display().to_string(),
        out: dst.display().to_string(),
        width: parsed.width,
        height: parsed.height,
        format: parsed.format.as_str().to_string(),
        mip_levels: parsed.levels.len(),
        bytes: bytes.len(),
    })
}

/// Decodes level 0 of a [`Ktx2Image`] into tightly packed RGBA8 bytes for CPU fallback upload.
pub fn decode_ktx2_level0_to_rgba(img: &Ktx2Image) -> Result<(u32, u32, Vec<u8>), String> {
    let lvl = img
        .levels
        .first()
        .ok_or_else(|| "KTX2 image has no mip levels".to_string())?;
    match img.format {
        Ktx2Format::Rgba8Srgb | Ktx2Format::Rgba8Unorm => {
            let need = (lvl.width * lvl.height * 4) as usize;
            if lvl.data.len() < need {
                return Err(format!(
                    "KTX2 RGBA8 level 0 too short ({} < {need})",
                    lvl.data.len()
                ));
            }
            Ok((lvl.width, lvl.height, lvl.data[..need].to_vec()))
        }
        Ktx2Format::Bc7Srgb | Ktx2Format::Bc7Unorm => Ok((
            lvl.width,
            lvl.height,
            decode_bc7_mode6_to_rgba(lvl.width, lvl.height, &lvl.data),
        )),
        Ktx2Format::Astc4x4Srgb | Ktx2Format::Astc4x4Unorm => Err(
            "CPU fallback decode for ASTC 4x4 is unavailable on adapters lacking TEXTURE_COMPRESSION_ASTC"
                .to_string(),
        ),
    }
}
