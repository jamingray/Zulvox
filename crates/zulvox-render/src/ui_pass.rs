//! Screen-space alpha-blended 2D UI overlay pass with SDF rounded bordered rects
//! and an embedded crisp 8x12 ASCII bitmap font atlas (`32..=126`).

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use zulvox_contract::{UiDocument, UiNode, UiNodeKind};
use zulvox_sim::World;
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use zulvox_ui::layout::glyph_advance_em;
use zulvox_ui::{ComputedUiNode, LINE_HEIGHT_FACTOR, layout_ui, parse_hex_rgba};

const ATLAS_COLS: u32 = 16;
const CELL_W: u32 = 64;
const CELL_H: u32 = 128;
const ATLAS_W: u32 = 1024; // 16 * 64
const ATLAS_H: u32 = 1024; // 6 * 128 = 768 <= 1024
const ATLAS_MIPS: u32 = 3; // 1024x1024, 512x512, 256x256
const TTF_BAKE_PX: f32 = 72.0;
const TTF_BASELINE_IN_CELL: f32 = 92.0;
const GLYPH_COUNT: usize = 95; // 0x20..=0x7E

#[derive(Debug, Clone, Copy)]
struct GlyphMetric {
    advance_em: f32,
    offset_x_px: f32,
    offset_y_px: f32,
    tight_w_px: f32,
    tight_h_px: f32,
    uv0: [f32; 2],
    uv1: [f32; 2],
    drawable: bool,
}

impl Default for GlyphMetric {
    fn default() -> Self {
        Self {
            advance_em: 0.5,
            offset_x_px: 0.0,
            offset_y_px: 0.0,
            tight_w_px: 0.0,
            tight_h_px: 0.0,
            uv0: [0.0, 0.0],
            uv1: [0.0, 0.0],
            drawable: false,
        }
    }
}

struct FontAtlasData {
    pixels: Vec<u8>,
    metrics: [GlyphMetric; GLYPH_COUNT],
}

fn font_atlas_data() -> &'static FontAtlasData {
    static DATA: OnceLock<FontAtlasData> = OnceLock::new();
    DATA.get_or_init(build_font_atlas_data)
}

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

    let aa = max(in.params.w, 0.15);
    let outer_cov = 1.0 - smoothstep(-aa, aa, dist);
    if (outer_cov <= 0.002) {
        discard;
    }

    let bw = max(in.params.x, 0.0);
    if (bw > 0.0 && in.border_color.a > 0.002) {
        let inner_cov = 1.0 - smoothstep(-aa, aa, dist + bw);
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

fn build_font_atlas_data() -> FontAtlasData {
    let mut pixels = vec![0u8; (ATLAS_W * ATLAS_H * 4) as usize];
    let mut metrics = [GlyphMetric::default(); GLYPH_COUNT];
    let font = FontRef::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT)
        .expect("embedded UBUNTU_LIGHT TTF font must parse");
    let scale = PxScale::from(TTF_BAKE_PX);
    let scaled = font.as_scaled(scale);
    for code in 0x20u32..=0x7Eu32 {
        let Some(ch) = char::from_u32(code) else {
            continue;
        };
        let idx = (code - 0x20) as usize;
        let gid = font.glyph_id(ch);
        let advance_em = scaled.h_advance(gid) / TTF_BAKE_PX;
        let cell_col = (idx as u32) % ATLAS_COLS;
        let cell_row = (idx as u32) / ATLAS_COLS;
        let ox = cell_col * CELL_W;
        let oy = cell_row * CELL_H;
        let mut glyph = gid.with_scale(scale);
        glyph.position = ab_glyph::point(0.0, 0.0);
        let Some(outlined) = font.outline_glyph(glyph) else {
            metrics[idx].advance_em = advance_em;
            continue;
        };
        let bounds = outlined.px_bounds();
        let gw = bounds.width().max(1.0);
        let gh = bounds.height().max(1.0);
        // Fit extra-wide glyphs comfortably within cell padding so mip levels never bleed.
        let fit_scale = (54.0 / gw).min(112.0 / gh).min(1.0);
        let x_pad = 4.0f32;
        let target_base_y = TTF_BASELINE_IN_CELL;
        outlined.draw(|gx, gy, cov| {
            let px_f = x_pad + gx as f32 * fit_scale;
            let py_f = target_base_y + (bounds.min.y + gy as f32) * fit_scale;
            let px = ox + (px_f.round().clamp(2.0, (CELL_W - 3) as f32) as u32);
            let py = oy + (py_f.round().clamp(2.0, (CELL_H - 3) as f32) as u32);
            let a = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
            let off = ((py * ATLAS_W + px) * 4) as usize;
            pixels[off] = 255;
            pixels[off + 1] = 255;
            pixels[off + 2] = 255;
            pixels[off + 3] = pixels[off + 3].max(a);
        });
        let y_top = (target_base_y + bounds.min.y * fit_scale).clamp(2.0, (CELL_H - 3) as f32);
        let tight_w = gw * fit_scale + 1.0;
        let tight_h = gh * fit_scale + 1.0;
        let u0 = (ox as f32 + x_pad - 0.5) / ATLAS_W as f32;
        let u1 = (ox as f32 + x_pad + gw * fit_scale + 0.5) / ATLAS_W as f32;
        let v0 = (oy as f32 + y_top - 0.5) / ATLAS_H as f32;
        let v1 = (oy as f32 + y_top + gh * fit_scale + 0.5) / ATLAS_H as f32;
        metrics[idx] = GlyphMetric {
            advance_em,
            offset_x_px: bounds.min.x * fit_scale - 0.5,
            offset_y_px: bounds.min.y * fit_scale - 0.5,
            tight_w_px: tight_w,
            tight_h_px: tight_h,
            uv0: [u0, v0],
            uv1: [u1, v1],
            drawable: true,
        };
    }
    FontAtlasData { pixels, metrics }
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
    aa_width: f32,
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
        q.aa_width,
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
    let atlas = font_atlas_data();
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

    let bake_s = fs / TTF_BAKE_PX;

    for (li, line) in lines.iter().enumerate() {
        let line_w: f32 = line.chars().map(|ch| glyph_advance_em(ch) * fs).sum();
        let start_x = if centered {
            inner_x + (inner_w - line_w) * 0.5
        } else {
            inner_x + padding[3].max(0.0)
        };
        let cy = start_y + li as f32 * line_h + (line_h - glyph_h) * 0.5;
        let baseline_y = cy + fs * 0.80;
        let mut cx = start_x;
        for ch in line.chars() {
            let code = ch as u32;
            if code < 0x20 {
                continue;
            }
            let glyph_idx = if (0x20..=0x7E).contains(&code) {
                (code - 0x20) as usize
            } else {
                (b'?' - 0x20) as usize
            };
            let metric = atlas.metrics[glyph_idx];
            if metric.drawable && code != 0x20 {
                let qw = metric.tight_w_px * bake_s;
                let qh = metric.tight_h_px * bake_s;
                let qx = cx + metric.offset_x_px * bake_s;
                let qy = baseline_y + metric.offset_y_px * bake_s;
                push_quad(
                    verts,
                    indices,
                    QuadSpec {
                        x: qx,
                        y: qy,
                        w: qw,
                        h: qh,
                        uv0: metric.uv0,
                        uv1: metric.uv1,
                        color,
                        border_color: [0.0; 4],
                        border_width: 0.0,
                        border_radius: 0.0,
                        is_glyph: true,
                        aa_width: 0.75,
                    },
                );
            }
            cx += metric.advance_em * fs;
        }
    }
}

fn collect_paddings(node: &UiNode, out: &mut Vec<[f32; 4]>) {
    out.push(node.style.padding.unwrap_or([0.0; 4]));
    for child in &node.children {
        collect_paddings(child, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_ui_geometry(
    doc: &UiDocument,
    logical_width: f32,
    logical_height: f32,
    ui_scale: f32,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    hovered_id: Option<&str>,
    pressed_id: Option<&str>,
) -> (Vec<UiVertex>, Vec<u32>) {
    let Ok(layout) = layout_ui(doc, logical_width, logical_height, strings, bindings) else {
        return (Vec::new(), Vec::new());
    };
    let aa_width = 0.75 / ui_scale.max(0.5);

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
                        aa_width,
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
                        aa_width,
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
                            aa_width,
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
                            aa_width,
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
                            aa_width,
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

        let atlas_rgba = &font_atlas_data().pixels;
        let font_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ui-font-atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: ATLAS_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut cur_w = ATLAS_W;
        let mut cur_h = ATLAS_H;
        let mut cur_pixels = atlas_rgba.clone();
        for mip in 0..ATLAS_MIPS {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &font_tex,
                    mip_level: mip,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &cur_pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(cur_w * 4),
                    rows_per_image: Some(cur_h),
                },
                wgpu::Extent3d {
                    width: cur_w,
                    height: cur_h,
                    depth_or_array_layers: 1,
                },
            );
            if mip + 1 < ATLAS_MIPS {
                let next_w = (cur_w / 2).max(1);
                let next_h = (cur_h / 2).max(1);
                let mut next_pixels = vec![0u8; (next_w * next_h * 4) as usize];
                for y in 0..next_h {
                    for x in 0..next_w {
                        let sx = (x * 2).min(cur_w - 1);
                        let sy = (y * 2).min(cur_h - 1);
                        let sx1 = (sx + 1).min(cur_w - 1);
                        let sy1 = (sy + 1).min(cur_h - 1);
                        let a00 = cur_pixels[((sy * cur_w + sx) * 4 + 3) as usize] as u32;
                        let a10 = cur_pixels[((sy * cur_w + sx1) * 4 + 3) as usize] as u32;
                        let a01 = cur_pixels[((sy1 * cur_w + sx) * 4 + 3) as usize] as u32;
                        let a11 = cur_pixels[((sy1 * cur_w + sx1) * 4 + 3) as usize] as u32;
                        let out_a = ((a00 + a10 + a01 + a11 + 2) / 4) as u8;
                        let dst = ((y * next_w + x) * 4) as usize;
                        next_pixels[dst] = 255;
                        next_pixels[dst + 1] = 255;
                        next_pixels[dst + 2] = 255;
                        next_pixels[dst + 3] = out_a;
                    }
                }
                cur_w = next_w;
                cur_h = next_h;
                cur_pixels = next_pixels;
            }
        }
        let font_view = font_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let font_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-ui-font-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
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
        self.encode_document_slot_scaled(
            device, queue, encoder, color_view, format, width, height, 1.0, doc, strings, bindings,
            hovered_id, pressed_id, slot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_document_slot_scaled(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        ui_scale: f32,
        doc: &UiDocument,
        strings: &BTreeMap<String, String>,
        bindings: &BTreeMap<String, String>,
        hovered_id: Option<&str>,
        pressed_id: Option<&str>,
        slot: usize,
    ) -> bool {
        let eff_scale = if ui_scale.is_finite() && ui_scale > 0.0 {
            ui_scale.clamp(0.5, 4.0)
        } else {
            1.0
        };
        let logical_w = (width as f32 / eff_scale).max(1.0);
        let logical_h = (height as f32 / eff_scale).max(1.0);
        let (verts, indices) = build_ui_geometry(
            doc, logical_w, logical_h, eff_scale, strings, bindings, hovered_id, pressed_id,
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
                viewport: [logical_w, logical_h, eff_scale, 0.0],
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
        self.encode_scaled(
            device, queue, encoder, color_view, format, width, height, 1.0, world, hovered_id,
            pressed_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_scaled(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        ui_scale: f32,
        world: &World,
        hovered_id: Option<&str>,
        pressed_id: Option<&str>,
    ) -> bool {
        let Some(ref doc) = world.scene.ui else {
            return false;
        };
        let bindings = world.ui_bindings();
        self.encode_document_slot_scaled(
            device,
            queue,
            encoder,
            color_view,
            format,
            width,
            height,
            ui_scale,
            doc,
            &world.scene.meta.strings,
            &bindings,
            hovered_id,
            pressed_id,
            0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proportional_glyph_metrics_match_zulvox_ui_and_span() {
        let atlas = font_atlas_data();
        for code in 0x20u32..=0x7Eu32 {
            let ch = char::from_u32(code).unwrap();
            let idx = (code - 0x20) as usize;
            let ui_adv = glyph_advance_em(ch);
            assert!(
                (atlas.metrics[idx].advance_em - ui_adv).abs() < 1e-5,
                "advance mismatch for {ch:?}: ui={ui_adv} atlas={}",
                atlas.metrics[idx].advance_em
            );
        }

        let dummy_node = ComputedUiNode {
            id: "lbl".to_string(),
            kind: UiNodeKind::Text,
            x: 0.0,
            y: 0.0,
            width: 400.0,
            height: 40.0,
            visible: true,
            text: None,
            text_key: None,
            action: None,
            value: None,
            max: None,
            font_size: 20.0,
            background: None,
            border_color: None,
            color: None,
            border_width: 0.0,
            border_radius: 0.0,
            opacity: 1.0,
            depth: 0,
        };
        let mut v_i = Vec::new();
        let mut i_i = Vec::new();
        push_text(&mut v_i, &mut i_i, "iiii", &dummy_node, [0.0; 4], [1.0; 4], false);

        let mut v_w = Vec::new();
        let mut i_w = Vec::new();
        push_text(&mut v_w, &mut i_w, "WWWW", &dummy_node, [0.0; 4], [1.0; 4], false);

        let span_x = |verts: &[UiVertex]| -> f32 {
            let min_x = verts.iter().map(|v| v.pos[0]).fold(f32::INFINITY, f32::min);
            let max_x = verts.iter().map(|v| v.pos[0]).fold(f32::NEG_INFINITY, f32::max);
            max_x - min_x
        };
        assert!(
            span_x(&v_i) < span_x(&v_w),
            "expected 'iiii' span ({}) < 'WWWW' span ({})",
            span_x(&v_i),
            span_x(&v_w)
        );
    }
}
