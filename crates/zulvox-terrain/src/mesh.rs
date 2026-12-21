use serde::{Deserialize, Serialize};
use zulvox_contract::TerrainComponent;

use crate::heightfield::{HeightfieldGrid, scrub_f32, smoothstep01};

const DEFAULT_LOW_COLOR: &str = "#4d7c4f";
const DEFAULT_MID_COLOR: &str = "#64748b";
const DEFAULT_HIGH_COLOR: &str = "#cbd5e1";

/// Indexed triangle mesh synthesized from a `HeightfieldGrid`.
///
/// Colors are stored in linear RGBA space for direct use by PBR vertex-color shaders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerrainMeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

/// Builds a centered, upward-facing CCW triangle mesh with smooth normals and linear vertex colors.
///
/// Cell diagonal subdivision `(i00, i01, i10)` / `(i01, i11, i10)` matches Rapier 3D's
/// default `HeightField` triangulation so visuals and physics align exactly.
pub fn build_terrain_mesh(grid: &HeightfieldGrid, comp: &TerrainComponent) -> TerrainMeshData {
    let w = grid.width;
    let d = grid.depth;
    if w < 2 || d < 2 || grid.heights.len() < (w as usize) * (d as usize) {
        return TerrainMeshData {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            indices: Vec::new(),
        };
    }

    let low = parse_color_linear(comp.low_color.as_deref(), DEFAULT_LOW_COLOR);
    let mid = parse_color_linear(comp.mid_color.as_deref(), DEFAULT_MID_COLOR);
    let high = parse_color_linear(comp.high_color.as_deref(), DEFAULT_HIGH_COLOR);

    let (min_h, max_h) = grid.min_max();
    let span = max_h - min_h;

    let vert_count = (w as usize) * (d as usize);
    let mut positions = Vec::with_capacity(vert_count);
    let mut normals = Vec::with_capacity(vert_count);
    let mut uvs = Vec::with_capacity(vert_count);
    let mut colors = Vec::with_capacity(vert_count);

    let denom_x = (w - 1) as f32;
    let denom_z = (d - 1) as f32;

    for iz in 0..d {
        let v = iz as f32 / denom_z;
        for ix in 0..w {
            let u = ix as f32 / denom_x;
            let [x, z] = grid.vertex_xz(ix, iz);
            let y = scrub_f32(grid.height_at(ix, iz));
            let normal = grid.sample_normal(x, z);
            let slope = normal[1].clamp(-1.0, 1.0).acos().to_degrees();

            let h_norm = if span > 1e-5 {
                ((y - min_h) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let height_col = if h_norm < 0.55 {
                let t = smoothstep01((h_norm - 0.25) / 0.30);
                lerp_rgba(low, mid, t)
            } else {
                let t = smoothstep01((h_norm - 0.55) / 0.30);
                lerp_rgba(mid, high, t)
            };

            // Steep slopes (> 28 deg strongly favor rock/mid color).
            let rock_t = smoothstep01((slope - 22.0) / 12.0);
            let color = lerp_rgba(height_col, mid, rock_t);

            positions.push([scrub_f32(x), y, scrub_f32(z)]);
            normals.push(normal);
            uvs.push([u, v]);
            colors.push(color);
        }
    }

    let cell_count = ((w - 1) as usize) * ((d - 1) as usize);
    let mut indices = Vec::with_capacity(cell_count * 6);
    for iz in 0..(d - 1) {
        for ix in 0..(w - 1) {
            let i00 = iz * w + ix;
            let i10 = i00 + 1;
            let i01 = i00 + w;
            let i11 = i01 + 1;

            // CCW upward-facing (+Y) winding matching Rapier 3D HeightField default split.
            indices.push(i00);
            indices.push(i01);
            indices.push(i10);

            indices.push(i01);
            indices.push(i11);
            indices.push(i10);
        }
    }

    TerrainMeshData {
        positions,
        normals,
        uvs,
        colors,
        indices,
    }
}

fn parse_color_linear(opt_hex: Option<&str>, fallback_hex: &str) -> [f32; 4] {
    opt_hex
        .and_then(parse_hex_rgba_linear)
        .or_else(|| parse_hex_rgba_linear(fallback_hex))
        .unwrap_or([0.5, 0.5, 0.5, 1.0])
}

/// Parses `#RGB`, `#RRGGBB`, or `#RRGGBBAA` into linear RGBA (alpha remains linear).
pub fn parse_hex_rgba_linear(hex: &str) -> Option<[f32; 4]> {
    let s = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    let (r, g, b, a) = match s.len() {
        3 => {
            let r = parse_hex_nibble(s.as_bytes()[0])?;
            let g = parse_hex_nibble(s.as_bytes()[1])?;
            let b = parse_hex_nibble(s.as_bytes()[2])?;
            (r * 17, g * 17, b * 17, 255)
        }
        6 => (
            u8::from_str_radix(&s[0..2], 16).ok()?,
            u8::from_str_radix(&s[2..4], 16).ok()?,
            u8::from_str_radix(&s[4..6], 16).ok()?,
            255,
        ),
        8 => (
            u8::from_str_radix(&s[0..2], 16).ok()?,
            u8::from_str_radix(&s[2..4], 16).ok()?,
            u8::from_str_radix(&s[4..6], 16).ok()?,
            u8::from_str_radix(&s[6..8], 16).ok()?,
        ),
        _ => return None,
    };
    Some([
        srgb_to_linear(r as f32 / 255.0),
        srgb_to_linear(g as f32 / 255.0),
        srgb_to_linear(b as f32 / 255.0),
        a as f32 / 255.0,
    ])
}

#[inline]
fn parse_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lerp_rgba(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let k = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
        a[3] + (b[3] - a[3]) * k,
    ]
}
