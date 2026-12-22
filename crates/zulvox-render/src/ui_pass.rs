//! Screen-space alpha-blended 2D UI overlay pass with SDF rounded bordered rects
//! and an embedded crisp 8x12 ASCII bitmap font atlas (`32..=126`).

use std::collections::{BTreeMap, HashMap};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use zulvox_contract::{UiDocument, UiNode, UiNodeKind};
use zulvox_sim::World;
use zulvox_ui::{CHAR_WIDTH_FACTOR, ComputedUiNode, LINE_HEIGHT_FACTOR, layout_ui, parse_hex_rgba};

const ATLAS_COLS: u32 = 16;
const ATLAS_ROWS: u32 = 6;
const CELL_W: u32 = 8;
const CELL_H: u32 = 12;
const ATLAS_W: u32 = ATLAS_COLS * CELL_W; // 128
const ATLAS_H: u32 = ATLAS_ROWS * CELL_H; // 72

const UI_SHADER_WGSL: &str = r#"
struct UiUniforms {
    viewport: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> ui_u: UiUniforms;

@group(1) @binding(0)
var t_font: texture_2d<f32>;
@group(1) @binding(1)
var s_font: sampler;

struct VertexIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) border_color: vec4<f32>,
    @location(4) rect_size: vec2<f32>,
    @location(5) params: vec4<f32>, // x=border_width, y=border_radius, z=mode (0=rect, 1=glyph), w=unused
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) border_color: vec4<f32>,
    @location(3) rect_size: vec2<f32>,
    @location(4) params: vec4<f32>,
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let vp = max(ui_u.viewport.xy, vec2<f32>(1.0, 1.0));
    let ndc_x = (in.pos.x / vp.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / vp.y) * 2.0;
    var out: VertexOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    out.border_color = in.border_color;
    out.rect_size = in.rect_size;
    out.params = in.params;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    if (in.params.z > 0.5) {
        let tex_a = textureSample(t_font, s_font, in.uv).a;
        let alpha = in.color.a * tex_a;
        if (alpha <= 0.004) {
            discard;
        }
        return vec4<f32>(in.color.rgb, alpha);
    }

    let half_size = max(in.rect_size * 0.5, vec2<f32>(0.5));
    let p = (in.uv - vec2<f32>(0.5)) * in.rect_size;
    let r = clamp(in.params.y, 0.0, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2<f32>(r);
    let dist = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;

    let outer_cov = 1.0 - smoothstep(-0.75, 0.75, dist);
    if (outer_cov <= 0.002) {
        discard;
    }

    let bw = max(in.params.x, 0.0);
    if (bw > 0.0 && in.border_color.a > 0.002) {
        let inner_cov = 1.0 - smoothstep(-0.75, 0.75, dist + bw);
        let fill_rgb = in.color.rgb;
        let fill_a = in.color.a;
        let border_rgb = in.border_color.rgb;
        let border_a = in.border_color.a;
        let out_a = mix(border_a, fill_a, inner_cov) * outer_cov;
        if (out_a <= 0.002) {
            discard;
        }
        let premul_rgb = mix(border_rgb * border_a, fill_rgb * fill_a, inner_cov);
        let denom = max(mix(border_a, fill_a, inner_cov), 0.0001);
        return vec4<f32>(premul_rgb / denom, out_a);
    }

    let final_a = in.color.a * outer_cov;
    if (final_a <= 0.002) {
        discard;
    }
    return vec4<f32>(in.color.rgb, final_a);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UiUniforms {
    viewport: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UiVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
    border_color: [f32; 4],
    rect_size: [f32; 2],
    params: [f32; 4],
}

const UI_VERTEX_ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
    0 => Float32x2,
    1 => Float32x2,
    2 => Float32x4,
    3 => Float32x4,
    4 => Float32x2,
    5 => Float32x4,
];

fn ui_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<UiVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &UI_VERTEX_ATTRS,
    }
}

/// Crisp 8x8 ASCII bitmap glyphs (`32..=126`), MSB = leftmost pixel (`0x80`),
/// packed into 8x12 atlas cells with vertical baseline/descender placement.
const FONT_8X8: [[u8; 8]; 95] = [
    // 0x20 ' '
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    // 0x21 '!'
    [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00],
    // 0x22 '"'
    [0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00],
    // 0x23 '#'
    [0x6C, 0x6C, 0xFE, 0x6C, 0xFE, 0x6C, 0x6C, 0x00],
    // 0x24 '$'
    [0x18, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x18, 0x00],
    // 0x25 '%'
    [0x00, 0xC6, 0xCC, 0x18, 0x30, 0x66, 0xC6, 0x00],
    // 0x26 '&'
    [0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00],
    // 0x27 '\''
    [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00],
    // 0x28 '('
    [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00],
    // 0x29 ')'
    [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00],
    // 0x2A '*'
    [0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00],
    // 0x2B '+'
    [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00],
    // 0x2C ','
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30],
    // 0x2D '-'
    [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
    // 0x2E '.'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
    // 0x2F '/'
    [0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x80, 0x00],
    // 0x30 '0'
    [0x7C, 0xC6, 0xCE, 0xDE, 0xF6, 0xE6, 0x7C, 0x00],
    // 0x31 '1'
    [0x18, 0x38, 0x78, 0x18, 0x18, 0x18, 0x7E, 0x00],
    // 0x32 '2'
    [0x7C, 0xC6, 0x06, 0x1C, 0x30, 0x66, 0xFE, 0x00],
    // 0x33 '3'
    [0x7C, 0xC6, 0x06, 0x3C, 0x06, 0xC6, 0x7C, 0x00],
    // 0x34 '4'
    [0x1C, 0x3C, 0x6C, 0xCC, 0xFE, 0x0C, 0x1E, 0x00],
    // 0x35 '5'
    [0xFE, 0xC0, 0xFC, 0x06, 0x06, 0xC6, 0x7C, 0x00],
    // 0x36 '6'
    [0x38, 0x60, 0xC0, 0xFC, 0xC6, 0xC6, 0x7C, 0x00],
    // 0x37 '7'
    [0xFE, 0xC6, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00],
    // 0x38 '8'
    [0x7C, 0xC6, 0xC6, 0x7C, 0xC6, 0xC6, 0x7C, 0x00],
    // 0x39 '9'
    [0x7C, 0xC6, 0xC6, 0x7E, 0x06, 0x0C, 0x78, 0x00],
    // 0x3A ':'
    [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00],
    // 0x3B ';'
    [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x30],
    // 0x3C '<'
    [0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00],
    // 0x3D '='
    [0x00, 0x00, 0x7E, 0x00, 0x00, 0x7E, 0x00, 0x00],
    // 0x3E '>'
    [0x30, 0x18, 0x0C, 0x06, 0x0C, 0x18, 0x30, 0x00],
    // 0x3F '?'
    [0x7C, 0xC6, 0x0C, 0x18, 0x18, 0x00, 0x18, 0x00],
    // 0x40 '@'
    [0x7C, 0xC6, 0xDE, 0xDE, 0xDE, 0xC0, 0x78, 0x00],
    // 0x41 'A'
    [0x38, 0x6C, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00],
    // 0x42 'B'
    [0xFC, 0x66, 0x66, 0x7C, 0x66, 0x66, 0xFC, 0x00],
    // 0x43 'C'
    [0x3C, 0x66, 0xC0, 0xC0, 0xC0, 0x66, 0x3C, 0x00],
    // 0x44 'D'
    [0xF8, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0xF8, 0x00],
    // 0x45 'E'
    [0xFE, 0x62, 0x68, 0x78, 0x68, 0x62, 0xFE, 0x00],
    // 0x46 'F'
    [0xFE, 0x62, 0x68, 0x78, 0x68, 0x60, 0xF0, 0x00],
    // 0x47 'G'
    [0x3C, 0x66, 0xC0, 0xC0, 0xCE, 0x66, 0x3A, 0x00],
    // 0x48 'H'
    [0xC6, 0xC6, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00],
    // 0x49 'I'
    [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
    // 0x4A 'J'
    [0x1E, 0x0C, 0x0C, 0x0C, 0xCC, 0xCC, 0x78, 0x00],
    // 0x4B 'K'
    [0xE6, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0xE6, 0x00],
    // 0x4C 'L'
    [0xF0, 0x60, 0x60, 0x60, 0x62, 0x66, 0xFE, 0x00],
    // 0x4D 'M'
    [0xC6, 0xEE, 0xFE, 0xFE, 0xD6, 0xC6, 0xC6, 0x00],
    // 0x4E 'N'
    [0xC6, 0xE6, 0xF6, 0xDE, 0xCE, 0xC6, 0xC6, 0x00],
    // 0x4F 'O'
    [0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
    // 0x50 'P'
    [0xFC, 0x66, 0x66, 0x7C, 0x60, 0x60, 0xF0, 0x00],
    // 0x51 'Q'
    [0x7C, 0xC6, 0xC6, 0xC6, 0xD6, 0xDC, 0x76, 0x00],
    // 0x52 'R'
    [0xFC, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0xE6, 0x00],
    // 0x53 'S'
    [0x7C, 0xC6, 0x60, 0x38, 0x0C, 0xC6, 0x7C, 0x00],
    // 0x54 'T'
    [0x7E, 0x5A, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
    // 0x55 'U'
    [0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
    // 0x56 'V'
    [0xC6, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00],
    // 0x57 'W'
    [0xC6, 0xC6, 0xD6, 0xFE, 0xFE, 0xEE, 0xC6, 0x00],
    // 0x58 'X'
    [0xC6, 0x6C, 0x38, 0x38, 0x38, 0x6C, 0xC6, 0x00],
    // 0x59 'Y'
    [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x00],
    // 0x5A 'Z'
    [0xFE, 0xC6, 0x8C, 0x18, 0x32, 0x66, 0xFE, 0x00],
    // 0x5B '['
    [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00],
    // 0x5C '\\'
    [0xC0, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x02, 0x00],
    // 0x5D ']'
    [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00],
    // 0x5E '^'
    [0x10, 0x38, 0x6C, 0xC6, 0x00, 0x00, 0x00, 0x00],
    // 0x5F '_'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF],
    // 0x60 '`'
    [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00],
    // 0x61 'a'
    [0x00, 0x00, 0x78, 0x0C, 0x7C, 0xCC, 0x76, 0x00],
    // 0x62 'b'
    [0xE0, 0x60, 0x7C, 0x66, 0x66, 0x66, 0xDC, 0x00],
    // 0x63 'c'
    [0x00, 0x00, 0x7C, 0xC6, 0xC0, 0xC6, 0x7C, 0x00],
    // 0x64 'd'
    [0x1C, 0x0C, 0x7C, 0xCC, 0xCC, 0xCC, 0x76, 0x00],
    // 0x65 'e'
    [0x00, 0x00, 0x7C, 0xC6, 0xFE, 0xC0, 0x7C, 0x00],
    // 0x66 'f'
    [0x3C, 0x66, 0x60, 0xF8, 0x60, 0x60, 0xF0, 0x00],
    // 0x67 'g'
    [0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0x78],
    // 0x68 'h'
    [0xE0, 0x60, 0x6C, 0x76, 0x66, 0x66, 0xE6, 0x00],
    // 0x69 'i'
    [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00],
    // 0x6A 'j'
    [0x06, 0x00, 0x06, 0x06, 0x06, 0x66, 0x66, 0x3C],
    // 0x6B 'k'
    [0xE0, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0xE6, 0x00],
    // 0x6C 'l'
    [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
    // 0x6D 'm'
    [0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xC6, 0xC6, 0x00],
    // 0x6E 'n'
    [0x00, 0x00, 0xDC, 0x66, 0x66, 0x66, 0x66, 0x00],
    // 0x6F 'o'
    [0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0x7C, 0x00],
    // 0x70 'p'
    [0x00, 0x00, 0xDC, 0x66, 0x66, 0x7C, 0x60, 0xF0],
    // 0x71 'q'
    [0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0x1E],
    // 0x72 'r'
    [0x00, 0x00, 0xDC, 0x76, 0x60, 0x60, 0xF0, 0x00],
    // 0x73 's'
    [0x00, 0x00, 0x7C, 0xC0, 0x7C, 0x06, 0xFC, 0x00],
    // 0x74 't'
    [0x30, 0x30, 0xFC, 0x30, 0x30, 0x36, 0x1C, 0x00],
    // 0x75 'u'
    [0x00, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0x76, 0x00],
    // 0x76 'v'
    [0x00, 0x00, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00],
    // 0x77 'w'
    [0x00, 0x00, 0xC6, 0xD6, 0xFE, 0xFE, 0x6C, 0x00],
    // 0x78 'x'
    [0x00, 0x00, 0xC6, 0x6C, 0x38, 0x6C, 0xC6, 0x00],
    // 0x79 'y'
    [0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0x7C],
    // 0x7A 'z'
    [0x00, 0x00, 0xFE, 0x8C, 0x18, 0x32, 0xFE, 0x00],
    // 0x7B '{'
    [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00],
    // 0x7C '|'
    [0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
    // 0x7D '}'
    [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00],
    // 0x7E '~'
    [0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
];

fn build_font_atlas_rgba() -> Vec<u8> {
    let mut pixels = vec![0u8; (ATLAS_W * ATLAS_H * 4) as usize];
    for (idx, glyph) in FONT_8X8.iter().enumerate() {
        let cell_col = (idx as u32) % ATLAS_COLS;
        let cell_row = (idx as u32) / ATLAS_COLS;
        let ox = cell_col * CELL_W;
        let oy = cell_row * CELL_H;
        let y_off = 2u32; // Center 8-row glyph inside 12-row cell with 2px top/bottom margin
        for (gy, &row_bits) in glyph.iter().enumerate() {
            let py = oy + y_off + gy as u32;
            for gx in 0..8u32 {
                if (row_bits & (0x80 >> gx)) != 0 {
                    let px = ox + gx;
                    let off = ((py * ATLAS_W + px) * 4) as usize;
                    pixels[off] = 255;
                    pixels[off + 1] = 255;
                    pixels[off + 2] = 255;
                    pixels[off + 3] = 255;
                }
            }
        }
    }
    pixels
}

fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn parse_ui_color_linear(hex: Option<&str>, fallback: [f32; 4], opacity: f32) -> [f32; 4] {
    let srgb = hex.and_then(parse_hex_rgba).unwrap_or(fallback);
    [
        srgb_to_linear(srgb[0]),
        srgb_to_linear(srgb[1]),
        srgb_to_linear(srgb[2]),
        (srgb[3] * opacity).clamp(0.0, 1.0),
    ]
}

fn tint_srgb(rgba: [f32; 4], delta: f32) -> [f32; 4] {
    [
        (rgba[0] + delta).clamp(0.0, 1.0),
        (rgba[1] + delta).clamp(0.0, 1.0),
        (rgba[2] + delta).clamp(0.0, 1.0),
        rgba[3],
    ]
}

struct QuadSpec {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    uv0: [f32; 2],
    uv1: [f32; 2],
    color: [f32; 4],
    border_color: [f32; 4],
    border_width: f32,
    border_radius: f32,
    is_glyph: bool,
}

fn push_quad(verts: &mut Vec<UiVertex>, indices: &mut Vec<u32>, q: QuadSpec) {
    if q.w <= 0.0 || q.h <= 0.0 {
        return;
    }
    let base = verts.len() as u32;
    let params = [
        q.border_width,
        q.border_radius,
        if q.is_glyph { 1.0 } else { 0.0 },
        0.0,
    ];
    let rect_size = [q.w, q.h];
    verts.push(UiVertex {
        pos: [q.x, q.y],
        uv: [q.uv0[0], q.uv0[1]],
        color: q.color,
        border_color: q.border_color,
        rect_size,
        params,
    });
    verts.push(UiVertex {
        pos: [q.x + q.w, q.y],
        uv: [q.uv1[0], q.uv0[1]],
        color: q.color,
        border_color: q.border_color,
        rect_size,
        params,
    });
    verts.push(UiVertex {
        pos: [q.x + q.w, q.y + q.h],
        uv: [q.uv1[0], q.uv1[1]],
        color: q.color,
        border_color: q.border_color,
        rect_size,
        params,
    });
    verts.push(UiVertex {
        pos: [q.x, q.y + q.h],
        uv: [q.uv0[0], q.uv1[1]],
        color: q.color,
        border_color: q.border_color,
        rect_size,
        params,
    });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn push_text(
    verts: &mut Vec<UiVertex>,
    indices: &mut Vec<u32>,
    text: &str,
    node: &ComputedUiNode,
    padding: [f32; 4],
    color: [f32; 4],
    centered: bool,
) {
    if text.is_empty() {
        return;
    }
    let fs = if node.font_size.is_finite() && node.font_size > 0.0 {
        node.font_size
    } else {
        16.0
    };
    let char_w = fs * CHAR_WIDTH_FACTOR;
    let line_h = fs * LINE_HEIGHT_FACTOR;
    let glyph_h = fs;
    let bw = node.border_width.max(0.0);

    let lines: Vec<&str> = text.split('\n').collect();
    let total_h = lines.len() as f32 * line_h;

    let inner_x = node.x + bw;
    let inner_y = node.y + bw;
    let inner_w = (node.width - 2.0 * bw).max(0.0);
    let inner_h = (node.height - 2.0 * bw).max(0.0);

    let start_y = if centered {
        inner_y + (inner_h - total_h) * 0.5
    } else {
        inner_y + padding[0].max(0.0)
    };

    let eps_u = 0.001 / ATLAS_W as f32;
    let eps_v = 0.001 / ATLAS_H as f32;

    for (li, line) in lines.iter().enumerate() {
        let line_w = line.chars().count() as f32 * char_w;
        let start_x = if centered {
            inner_x + (inner_w - line_w) * 0.5
        } else {
            inner_x + padding[3].max(0.0)
        };
        let cy = start_y + li as f32 * line_h + (line_h - glyph_h) * 0.5;
        let mut cx = start_x;
        for ch in line.chars() {
            let code = ch as u32;
            if code == 0x20 {
                cx += char_w;
                continue;
            }
            if code < 0x20 {
                continue;
            }
            let glyph_idx = if (0x20..=0x7E).contains(&code) {
                code - 0x20
            } else {
                (b'?' - 0x20) as u32
            };
            let col = glyph_idx % ATLAS_COLS;
            let row = glyph_idx / ATLAS_COLS;
            let u0 = (col * CELL_W) as f32 / ATLAS_W as f32 + eps_u;
            let u1 = ((col + 1) * CELL_W) as f32 / ATLAS_W as f32 - eps_u;
            let v0 = (row * CELL_H) as f32 / ATLAS_H as f32 + eps_v;
            let v1 = ((row + 1) * CELL_H) as f32 / ATLAS_H as f32 - eps_v;
            push_quad(
                verts,
                indices,
                QuadSpec {
                    x: cx,
                    y: cy,
                    w: char_w,
                    h: glyph_h,
                    uv0: [u0, v0],
                    uv1: [u1, v1],
                    color,
                    border_color: [0.0; 4],
                    border_width: 0.0,
                    border_radius: 0.0,
                    is_glyph: true,
                },
            );
            cx += char_w;
        }
    }
}

fn collect_paddings(node: &UiNode, out: &mut Vec<[f32; 4]>) {
    out.push(node.style.padding.unwrap_or([0.0; 4]));
    for child in &node.children {
        collect_paddings(child, out);
    }
}

fn build_ui_geometry(
    doc: &UiDocument,
    width: u32,
    height: u32,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    hovered_id: Option<&str>,
    pressed_id: Option<&str>,
) -> (Vec<UiVertex>, Vec<u32>) {
    let Ok(layout) = layout_ui(doc, width as f32, height as f32, strings, bindings) else {
        return (Vec::new(), Vec::new());
    };

    let mut paddings = Vec::with_capacity(layout.nodes.len());
    collect_paddings(&doc.root, &mut paddings);

    let mut verts = Vec::new();
    let mut indices = Vec::new();

    for (idx, node) in layout.nodes.iter().enumerate() {
        if !node.visible || node.opacity <= 0.001 || node.width <= 0.0 || node.height <= 0.0 {
            continue;
        }
        let padding = paddings.get(idx).copied().unwrap_or([0.0; 4]);
        let is_interactive = node.kind == UiNodeKind::Button || node.action.is_some();
        let is_hovered = is_interactive && hovered_id == Some(node.id.as_str());
        let is_pressed = is_interactive && pressed_id == Some(node.id.as_str());
        let bw = node.border_width.max(0.0);
        let br = node.border_radius.max(0.0);

        match node.kind {
            UiNodeKind::Panel | UiNodeKind::Badge | UiNodeKind::Button => {
                let default_bg = match node.kind {
                    UiNodeKind::Panel => [0.059, 0.090, 0.165, 0.85], // #0f172ad9
                    UiNodeKind::Badge => [0.118, 0.161, 0.231, 0.95], // #1e293b
                    UiNodeKind::Button => [0.145, 0.388, 0.922, 1.0], // #2563eb
                    _ => [0.0, 0.0, 0.0, 0.0],
                };
                let mut bg_srgb = node
                    .background
                    .as_deref()
                    .and_then(parse_hex_rgba)
                    .unwrap_or(default_bg);
                if is_pressed {
                    bg_srgb = tint_srgb(bg_srgb, -0.14);
                } else if is_hovered {
                    bg_srgb = tint_srgb(bg_srgb, 0.14);
                }
                let bg = [
                    srgb_to_linear(bg_srgb[0]),
                    srgb_to_linear(bg_srgb[1]),
                    srgb_to_linear(bg_srgb[2]),
                    (bg_srgb[3] * node.opacity).clamp(0.0, 1.0),
                ];

                let border_fallback = if is_hovered && node.kind == UiNodeKind::Button {
                    [0.576, 0.773, 0.992, 1.0] // #93c5fd
                } else {
                    [0.278, 0.333, 0.412, 1.0] // #475569
                };
                let eff_bw = if bw > 0.0 {
                    bw
                } else if is_hovered && node.kind == UiNodeKind::Button {
                    2.0
                } else {
                    0.0
                };
                let border = if eff_bw > 0.0 {
                    let b_hex = if is_hovered && node.kind == UiNodeKind::Button {
                        None
                    } else {
                        node.border_color.as_deref()
                    };
                    parse_ui_color_linear(b_hex, border_fallback, node.opacity)
                } else {
                    [0.0; 4]
                };

                push_quad(
                    &mut verts,
                    &mut indices,
                    QuadSpec {
                        x: node.x,
                        y: node.y,
                        w: node.width,
                        h: node.height,
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: bg,
                        border_color: border,
                        border_width: eff_bw,
                        border_radius: br,
                        is_glyph: false,
                    },
                );

                if let Some(ref text) = node.text {
                    let fg = parse_ui_color_linear(
                        node.color.as_deref(),
                        [0.973, 0.980, 0.988, 1.0], // #f8fafc
                        node.opacity,
                    );
                    let centered = matches!(node.kind, UiNodeKind::Button | UiNodeKind::Badge);
                    push_text(&mut verts, &mut indices, text, node, padding, fg, centered);
                }
            }
            UiNodeKind::ProgressBar => {
                let track_bg = parse_ui_color_linear(
                    node.background.as_deref(),
                    [0.118, 0.161, 0.231, 0.95], // #1e293b
                    node.opacity,
                );
                let border = if bw > 0.0 {
                    parse_ui_color_linear(
                        node.border_color.as_deref(),
                        [0.278, 0.333, 0.412, 1.0],
                        node.opacity,
                    )
                } else {
                    [0.0; 4]
                };
                push_quad(
                    &mut verts,
                    &mut indices,
                    QuadSpec {
                        x: node.x,
                        y: node.y,
                        w: node.width,
                        h: node.height,
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: track_bg,
                        border_color: border,
                        border_width: bw,
                        border_radius: br,
                        is_glyph: false,
                    },
                );

                let max_v = node.max.unwrap_or(1.0);
                let val = node.value.unwrap_or(0.0);
                let ratio = if max_v.is_finite() && max_v > 0.0 && val.is_finite() {
                    (val / max_v).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if ratio > 0.001 {
                    let fill_x = node.x + bw;
                    let fill_y = node.y + bw;
                    let inner_w = (node.width - 2.0 * bw).max(0.0);
                    let inner_h = (node.height - 2.0 * bw).max(0.0);
                    let fill_w = inner_w * ratio;
                    let fill_r = (br - bw).max(0.0);
                    let fill_col = parse_ui_color_linear(
                        node.color.as_deref(),
                        [0.133, 0.773, 0.369, 1.0], // #22c55e
                        node.opacity,
                    );
                    push_quad(
                        &mut verts,
                        &mut indices,
                        QuadSpec {
                            x: fill_x,
                            y: fill_y,
                            w: fill_w,
                            h: inner_h,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: fill_col,
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: fill_r,
                            is_glyph: false,
                        },
                    );
                }
            }
            UiNodeKind::Text => {
                if node.background.is_some() || (bw > 0.0 && node.border_color.is_some()) {
                    let bg = parse_ui_color_linear(
                        node.background.as_deref(),
                        [0.0, 0.0, 0.0, 0.0],
                        node.opacity,
                    );
                    let border = parse_ui_color_linear(
                        node.border_color.as_deref(),
                        [0.278, 0.333, 0.412, 1.0],
                        node.opacity,
                    );
                    push_quad(
                        &mut verts,
                        &mut indices,
                        QuadSpec {
                            x: node.x,
                            y: node.y,
                            w: node.width,
                            h: node.height,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: bg,
                            border_color: border,
                            border_width: bw,
                            border_radius: br,
                            is_glyph: false,
                        },
                    );
                }
                if let Some(ref text) = node.text {
                    let fg = parse_ui_color_linear(
                        node.color.as_deref(),
                        [0.973, 0.980, 0.988, 1.0],
                        node.opacity,
                    );
                    push_text(&mut verts, &mut indices, text, node, padding, fg, false);
                }
            }
            UiNodeKind::Container | UiNodeKind::Spacer | UiNodeKind::Image => {
                let draw_bg = node.background.is_some();
                let draw_border = bw > 0.0 && node.border_color.is_some();
                if draw_bg || draw_border {
                    let bg = parse_ui_color_linear(
                        node.background.as_deref(),
                        [0.0, 0.0, 0.0, 0.0],
                        node.opacity,
                    );
                    let border = if draw_border {
                        parse_ui_color_linear(
                            node.border_color.as_deref(),
                            [0.278, 0.333, 0.412, 1.0],
                            node.opacity,
                        )
                    } else {
                        [0.0; 4]
                    };
                    push_quad(
                        &mut verts,
                        &mut indices,
                        QuadSpec {
                            x: node.x,
                            y: node.y,
                            w: node.width,
                            h: node.height,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: bg,
                            border_color: border,
                            border_width: if draw_border { bw } else { 0.0 },
                            border_radius: br,
                            is_glyph: false,
                        },
                    );
                }
            }
        }
    }

    (verts, indices)
}

struct UiLayerBuffers {
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    vb: wgpu::Buffer,
    vb_capacity: usize,
    ib: wgpu::Buffer,
    ib_capacity: usize,
}

impl UiLayerBuffers {
    fn new(device: &wgpu::Device, uniform_bgl: &wgpu::BindGroupLayout, label_suffix: &str) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("zulvox-ui-ubo-{label_suffix}")),
            contents: bytemuck::bytes_of(&UiUniforms {
                viewport: [1280.0, 720.0, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("zulvox-ui-ubo-bg-{label_suffix}")),
            layout: uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });
        let vb_capacity = 1024usize;
        let ib_capacity = 1536usize;
        let vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("zulvox-ui-vb-{label_suffix}")),
            size: (vb_capacity * std::mem::size_of::<UiVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ib = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("zulvox-ui-ib-{label_suffix}")),
            size: (ib_capacity * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            uniform_buf,
            uniform_bg,
            vb,
            vb_capacity,
            ib,
            ib_capacity,
        }
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, verts: usize, indices: usize) {
        if verts > self.vb_capacity {
            let cap = verts.next_power_of_two().max(1024);
            self.vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-ui-vb"),
                size: (cap * std::mem::size_of::<UiVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vb_capacity = cap;
        }
        if indices > self.ib_capacity {
            let cap = indices.next_power_of_two().max(1536);
            self.ib = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zulvox-ui-ib"),
                size: (cap * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.ib_capacity = cap;
        }
    }
}

/// GPU 2D UI overlay pass rendered after the world color pass with `LoadOp::Load` and no depth test.
pub struct UiPass {
    shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    uniform_bgl: wgpu::BindGroupLayout,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    font_bg: wgpu::BindGroup,
    layers: Vec<UiLayerBuffers>,
}

impl UiPass {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-ui-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let font_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-ui-font-bgl"),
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-ui-shader"),
            source: wgpu::ShaderSource::Wgsl(UI_SHADER_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-ui-layout"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&font_bgl)],
            immediate_size: 0,
        });

        let atlas_rgba = build_font_atlas_rgba();
        let font_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ui-font-atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &font_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas_rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_W * 4),
                rows_per_image: Some(ATLAS_H),
            },
            wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
        );
        let font_view = font_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let font_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-ui-font-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..wgpu::SamplerDescriptor::default()
        });
        let font_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-ui-font-bg"),
            layout: &font_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&font_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&font_sampler),
                },
            ],
        });

        let layers = vec![UiLayerBuffers::new(device, &uniform_bgl, "0")];

        Self {
            shader,
            layout,
            uniform_bgl,
            pipelines: HashMap::new(),
            font_bg,
            layers,
        }
    }

    pub fn ensure_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-ui-pipeline"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(ui_vertex_layout())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(format, pipe);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_document(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        doc: &UiDocument,
        strings: &BTreeMap<String, String>,
        bindings: &BTreeMap<String, String>,
        hovered_id: Option<&str>,
        pressed_id: Option<&str>,
    ) {
        self.encode_document_slot(
            device, queue, encoder, color_view, format, width, height, doc, strings, bindings,
            hovered_id, pressed_id, 0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_document_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        doc: &UiDocument,
        strings: &BTreeMap<String, String>,
        bindings: &BTreeMap<String, String>,
        hovered_id: Option<&str>,
        pressed_id: Option<&str>,
        slot: usize,
    ) -> bool {
        let (verts, indices) = build_ui_geometry(
            doc, width, height, strings, bindings, hovered_id, pressed_id,
        );
        if indices.is_empty() {
            return false;
        }
        self.ensure_pipeline(device, format);
        while self.layers.len() <= slot {
            let suffix = self.layers.len().to_string();
            self.layers
                .push(UiLayerBuffers::new(device, &self.uniform_bgl, &suffix));
        }
        let layer = &mut self.layers[slot];
        layer.ensure_capacity(device, verts.len(), indices.len());
        queue.write_buffer(
            &layer.uniform_buf,
            0,
            bytemuck::bytes_of(&UiUniforms {
                viewport: [width as f32, height as f32, 0.0, 0.0],
            }),
        );
        queue.write_buffer(&layer.vb, 0, bytemuck::cast_slice(&verts));
        queue.write_buffer(&layer.ib, 0, bytemuck::cast_slice(&indices));

        let pipe = &self.pipelines[&format];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(if slot == 0 {
                "zulvox-ui-pass"
            } else {
                "zulvox-ui-overlay-pass"
            }),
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
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &layer.uniform_bg, &[]);
        pass.set_bind_group(1, &self.font_bg, &[]);
        pass.set_vertex_buffer(0, layer.vb.slice(..));
        pass.set_index_buffer(layer.ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        world: &World,
        hovered_id: Option<&str>,
        pressed_id: Option<&str>,
    ) -> bool {
        let Some(ref doc) = world.scene.ui else {
            return false;
        };
        let bindings = world.ui_bindings();
        self.encode_document_slot(
            device,
            queue,
            encoder,
            color_view,
            format,
            width,
            height,
            doc,
            &world.scene.meta.strings,
            &bindings,
            hovered_id,
            pressed_id,
            0,
        )
    }
}
