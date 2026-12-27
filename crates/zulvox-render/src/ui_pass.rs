//! Screen-space alpha-blended 2D UI overlay pass with SDF rounded bordered rects
//! and an embedded crisp 8x12 ASCII bitmap font atlas (`32..=126`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::asset_cache::{
    AssetCacheKind, AssetCacheStats, AssetResidencyTracker, MAX_ASSET_LOAD_RETRIES, TypedAssetKey,
    cache_id_matches_source, hash_import_options, is_safe_relative_path as is_safe_cache_rel_path,
    normalize_asset_source,
};
use crate::fallback_glyphs::{
    FallbackGlyphBitmap, rasterize_cluster_fallback, rasterize_fallback_glyph,
};

use ab_glyph::{Font, FontArc, FontRef, PxScale, ScaleFont};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use zulvox_contract::{
    AssetDecl, FontDocument, UiDocument, UiImageRendering, UiNode, UiNodeKind,
    UiProgressOrientation, parse_font_json,
};
use zulvox_sim::World;
use zulvox_ui::text::{
    TextDirection, TextEditState, builtin_glyph_advance_em, caret_x_in_shaped_line,
    shape_and_measure_text, shape_and_measure_text_with_provider,
};
use zulvox_ui::{
    AccessibilitySettings, ComputedUiNode, UiFontMetrics, UiLayoutOptions, layout_ui_with_options,
    parse_hex_rgba,
};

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
    if (in.params.z > 1.5) {
        let tex_c = textureSample(t_font, s_font, in.uv);
        let out_a = tex_c.a * in.color.a;
        if (out_a <= 0.004) {
            discard;
        }
        return vec4<f32>(tex_c.rgb * in.color.rgb, out_a);
    }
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
    mode: f32,
    aa_width: f32,
}

fn push_quad(verts: &mut Vec<UiVertex>, indices: &mut Vec<u32>, q: QuadSpec) {
    if q.w <= 0.0 || q.h <= 0.0 {
        return;
    }
    let base = verts.len() as u32;
    let params = [q.border_width, q.border_radius, q.mode, q.aa_width];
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

const ATLAS_ROWS: u32 = 8; // 8 * 128 = 1024
const ATLAS_SLOTS_PER_PAGE: u32 = ATLAS_COLS * ATLAS_ROWS; // 128

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum UiBindTarget {
    DefaultFont {
        page: usize,
        anti_alias: bool,
    },
    CustomTtf {
        key: String,
        anti_alias: bool,
        page: usize,
    },
    BitmapFont {
        key: String,
        anti_alias: bool,
    },
    Image {
        key: String,
        pixelated: bool,
    },
}

struct UiDrawBatch {
    bind: UiBindTarget,
    verts: Vec<UiVertex>,
    indices: Vec<u32>,
}

struct UiImageTex {
    _tex: wgpu::Texture,
    bg_linear: wgpu::BindGroup,
    bg_nearest: wgpu::BindGroup,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Copy)]
struct BitmapGlyph {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    x_offset: f32,
    y_offset: f32,
    x_advance: f32,
}

#[derive(Debug, Clone)]
enum CpuFontData {
    Ttf {
        font: FontArc,
    },
    Bitmap {
        tex_w: u32,
        tex_h: u32,
        rgba: Vec<u8>,
        tex_source: String,
        line_height: f32,
        base_size: f32,
        anti_alias: bool,
        glyphs: HashMap<char, BitmapGlyph>,
        fallback_advance: f32,
    },
}

#[derive(Default)]
struct UiFontLibraryInner {
    project_root: Option<PathBuf>,
    project_generation: u64,
    assets: BTreeMap<String, AssetDecl>,
    dependency_revisions: HashMap<String, u64>,
    fonts: HashMap<(u64, String, u64), CpuFontData>,
    failed_attempts: HashMap<(u64, String, u64), u32>,
    bitmap_tex_deps: HashMap<String, String>,
}

/// CPU-side custom font & bitmap font loader and [`UiFontMetrics`] implementation (`v3.4.0`, `GAP-1`).
pub struct UiFontLibrary {
    inner: Mutex<UiFontLibraryInner>,
}

impl Default for UiFontLibrary {
    fn default() -> Self {
        Self::new(None)
    }
}

impl UiFontLibrary {
    pub fn new(project_root: Option<PathBuf>) -> Self {
        Self {
            inner: Mutex::new(UiFontLibraryInner {
                project_root,
                project_generation: 0,
                assets: BTreeMap::new(),
                dependency_revisions: HashMap::new(),
                fonts: HashMap::new(),
                failed_attempts: HashMap::new(),
                bitmap_tex_deps: HashMap::new(),
            }),
        }
    }

    pub fn set_project_root(&self, root: Option<PathBuf>) {
        let next_gen = {
            let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if guard.project_root != root {
                guard.project_generation.wrapping_add(1)
            } else {
                guard.project_generation
            }
        };
        self.set_project_root_with_generation(root, next_gen);
    }

    pub fn set_project_root_with_generation(&self, root: Option<PathBuf>, project_generation: u64) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.project_root = root;
        guard.project_generation = project_generation;
        guard.fonts.clear();
        guard.failed_attempts.clear();
        guard.bitmap_tex_deps.clear();
    }

    pub fn sync_assets(&self, assets: &BTreeMap<String, AssetDecl>) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if guard.assets != *assets {
            guard.assets = assets.clone();
            guard.fonts.clear();
            guard.failed_attempts.clear();
        }
    }

    pub fn invalidate_asset(&self, rel_path_or_key: &str) -> Vec<String> {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let mut targets = BTreeSet::new();
        let norm = normalize_asset_source(rel_path_or_key);
        if !norm.is_empty() {
            targets.insert(norm.clone());
        }
        if let Some(decl) = guard.assets.get(rel_path_or_key) {
            targets.insert(normalize_asset_source(&decl.path));
        }
        let dependent_fonts: Vec<String> = guard
            .bitmap_tex_deps
            .iter()
            .filter(|(_, tex_src)| targets.contains(*tex_src))
            .map(|(font_src, _)| font_src.clone())
            .collect();
        for f in dependent_fonts {
            targets.insert(f);
        }
        for t in &targets {
            let rev = guard.dependency_revisions.entry(t.clone()).or_insert(0);
            *rev = rev.wrapping_add(1);
        }
        guard.fonts.retain(|(_, src, _), _| !targets.contains(src));
        guard
            .failed_attempts
            .retain(|(_, src, _), _| !targets.contains(src));
        guard
            .bitmap_tex_deps
            .retain(|font_src, tex_src| !targets.contains(font_src) && !targets.contains(tex_src));
        targets.into_iter().collect()
    }

    pub fn failed_count(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.failed_attempts.len()
    }

    fn resolve_font(&self, font_ref: &str) -> Option<(TypedAssetKey, CpuFontData)> {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let raw_rel = guard
            .assets
            .get(font_ref)
            .map(|d| d.path.as_str())
            .unwrap_or(font_ref);
        let rel = normalize_asset_source(raw_rel);
        if rel.is_empty() || !is_safe_cache_rel_path(&rel) {
            return None;
        }
        let pgen = guard.project_generation;
        let dep_rev = guard.dependency_revisions.get(&rel).copied().unwrap_or(0);
        let cache_key = (pgen, rel.clone(), dep_rev);
        if let Some(cached) = guard.fonts.get(&cache_key) {
            let typed = TypedAssetKey::new(pgen, AssetCacheKind::Font, &rel, 0, dep_rev);
            return Some((typed, cached.clone()));
        }
        let attempts = guard.failed_attempts.get(&cache_key).copied().unwrap_or(0);
        if attempts >= MAX_ASSET_LOAD_RETRIES {
            return None;
        }
        let loaded = guard
            .project_root
            .as_deref()
            .and_then(|root| load_cpu_font(root, &guard.assets, &rel));
        if let Some(data) = loaded {
            if let CpuFontData::Bitmap { ref tex_source, .. } = data {
                guard
                    .bitmap_tex_deps
                    .insert(rel.clone(), tex_source.clone());
            }
            guard.failed_attempts.remove(&cache_key);
            guard.fonts.insert(cache_key, data.clone());
            let typed = TypedAssetKey::new(pgen, AssetCacheKind::Font, &rel, 0, dep_rev);
            Some((typed, data))
        } else {
            guard.failed_attempts.insert(cache_key, attempts + 1);
            None
        }
    }

    pub fn measure_line_width(&self, line: &str, font_size: f32, font_asset: Option<&str>) -> f32 {
        let fs = if font_size.is_finite() && font_size > 0.0 {
            font_size
        } else {
            16.0
        };
        if let Some(fref) = font_asset
            && let Some((_, data)) = self.resolve_font(fref)
        {
            return match data {
                CpuFontData::Ttf { font } => {
                    let scaled = font.as_scaled(PxScale::from(TTF_BAKE_PX));
                    shape_and_measure_text_with_provider(line, fs, None, &mut |ch, cluster| {
                        let gid = font.glyph_id(ch);
                        if gid.0 != 0 {
                            scaled.h_advance(gid) / TTF_BAKE_PX
                        } else {
                            builtin_glyph_advance_em(ch, cluster)
                        }
                    })
                    .width_px
                }
                CpuFontData::Bitmap {
                    line_height,
                    base_size,
                    glyphs,
                    fallback_advance,
                    ..
                } => {
                    let base = if base_size > 0.0 {
                        base_size
                    } else {
                        line_height.max(1.0)
                    };
                    let scale = fs / base;
                    let line_h = line_height * scale;
                    shape_and_measure_text_with_provider(
                        line,
                        fs,
                        Some(line_h),
                        &mut |ch, _cluster| {
                            let adv = glyphs
                                .get(&ch)
                                .map(|g| g.x_advance)
                                .or_else(|| glyphs.get(&' ').map(|g| g.x_advance))
                                .unwrap_or(fallback_advance);
                            adv / base
                        },
                    )
                    .width_px
                }
            };
        }
        shape_and_measure_text(line, fs).width_px
    }
}

impl UiFontMetrics for UiFontLibrary {
    fn measure_text(
        &self,
        text: &str,
        font_size: f32,
        font_asset: Option<&str>,
    ) -> Option<(f32, f32)> {
        let fref = font_asset?.trim();
        if fref.is_empty() {
            return None;
        }
        let (_, data) = self.resolve_font(fref)?;
        if text.is_empty() {
            return Some((0.0, 0.0));
        }
        let fs = if font_size.is_finite() && font_size > 0.0 {
            font_size
        } else {
            16.0
        };
        match data {
            CpuFontData::Ttf { ref font } => {
                let scaled = font.as_scaled(PxScale::from(TTF_BAKE_PX));
                let shaped =
                    shape_and_measure_text_with_provider(text, fs, None, &mut |ch, cluster| {
                        let gid = font.glyph_id(ch);
                        if gid.0 != 0 {
                            scaled.h_advance(gid) / TTF_BAKE_PX
                        } else {
                            builtin_glyph_advance_em(ch, cluster)
                        }
                    });
                Some((shaped.width_px, shaped.height_px))
            }
            CpuFontData::Bitmap {
                line_height,
                base_size,
                ref glyphs,
                fallback_advance,
                ..
            } => {
                let base = if base_size > 0.0 {
                    base_size
                } else {
                    line_height.max(1.0)
                };
                let scale = fs / base;
                let line_h = line_height * scale;
                let shaped = shape_and_measure_text_with_provider(
                    text,
                    fs,
                    Some(line_h),
                    &mut |ch, _cluster| {
                        let adv = glyphs
                            .get(&ch)
                            .map(|g| g.x_advance)
                            .or_else(|| glyphs.get(&' ').map(|g| g.x_advance))
                            .unwrap_or(fallback_advance);
                        adv / base
                    },
                );
                Some((shaped.width_px, shaped.height_px))
            }
        }
    }
}

fn is_safe_rel_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') {
        return false;
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    path.split(['/', '\\']).all(|seg| seg != "..")
}

fn decode_image_rgba(path: &Path) -> Option<(u32, u32, Vec<u8>)> {
    let bytes = std::fs::read(path).ok()?;
    if crate::ktx2::is_ktx2_path(path) || crate::ktx2::is_ktx2_bytes(&bytes) {
        let img = crate::ktx2::parse_ktx2(&bytes).ok()?;
        crate::ktx2::decode_ktx2_level0_to_rgba(&img).ok()
    } else {
        let img = image::load_from_memory(&bytes).ok()?.to_rgba8();
        let (w, h) = img.dimensions();
        Some((w, h, img.into_raw()))
    }
}

fn resolve_font_texture_path(
    project_root: &Path,
    assets: &BTreeMap<String, AssetDecl>,
    font_rel: &str,
    tex_ref: &str,
) -> Option<(String, PathBuf)> {
    let trimmed = tex_ref.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(decl) = assets.get(trimmed) {
        let rel = decl.path.replace('\\', "/");
        if is_safe_rel_path(&rel) {
            let full = project_root.join(&rel);
            if full.is_file() {
                return Some((rel, full));
            }
        }
        return None;
    }
    if !is_safe_rel_path(trimmed) {
        return None;
    }
    let font_dir = Path::new(font_rel).parent();
    if let Some(dir) = font_dir {
        let rel_candidate = dir.join(trimmed).to_string_lossy().replace('\\', "/");
        if is_safe_rel_path(&rel_candidate) {
            let full_candidate = project_root.join(&rel_candidate);
            if full_candidate.is_file() {
                return Some((rel_candidate, full_candidate));
            }
        }
    }
    let root_rel = trimmed.replace('\\', "/");
    let full_root = project_root.join(&root_rel);
    if full_root.is_file() {
        return Some((root_rel, full_root));
    }
    None
}

fn parse_bmfont_kv_tokens(line: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let key_start = i;
        while i < len && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] != b'=' {
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        let key = &line[key_start..i];
        i += 1; // skip '='
        let val = if i < len && bytes[i] == b'"' {
            i += 1;
            let val_start = i;
            while i < len && bytes[i] != b'"' {
                i += 1;
            }
            let s = &line[val_start..i];
            if i < len && bytes[i] == b'"' {
                i += 1;
            }
            s.to_string()
        } else {
            let val_start = i;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            line[val_start..i].to_string()
        };
        map.insert(key.to_string(), val);
    }
    map
}

fn parse_glyph_key(key: &str) -> Option<char> {
    let mut chars = key.chars();
    if let Some(ch) = chars.next()
        && chars.next().is_none()
    {
        return Some(ch);
    }
    key.parse::<u32>().ok().and_then(char::from_u32)
}

fn load_cpu_font(
    project_root: &Path,
    assets: &BTreeMap<String, AssetDecl>,
    font_rel: &str,
) -> Option<CpuFontData> {
    let full = project_root.join(font_rel);
    let lower = font_rel.to_ascii_lowercase();
    if lower.ends_with(".ttf") || lower.ends_with(".otf") || lower.ends_with(".ttc") {
        let bytes = std::fs::read(&full).ok()?;
        let font = FontArc::try_from_vec(bytes).ok()?;
        return Some(CpuFontData::Ttf { font });
    }
    if lower.ends_with(".font.json") {
        let raw = std::fs::read_to_string(&full).ok()?;
        let doc: FontDocument = parse_font_json(&raw).ok()?;
        let (tex_rel_key, tex_full) =
            resolve_font_texture_path(project_root, assets, font_rel, &doc.texture)?;
        let (tex_w, tex_h, rgba) = decode_image_rgba(&tex_full)?;
        let mut glyphs = HashMap::new();
        if let Some(ref grid) = doc.grid {
            let cols = grid.cols.max(1);
            let adv = grid.advance_px.unwrap_or(grid.cell_width as f32);
            for i in 0..grid.char_count {
                let Some(code) = grid.first_char.checked_add(i) else {
                    break;
                };
                if code > 0x10_FFFF {
                    break;
                }
                let Some(ch) = char::from_u32(code) else {
                    continue;
                };
                let col = i % cols;
                let row = i / cols;
                glyphs.insert(
                    ch,
                    BitmapGlyph {
                        x: col * grid.cell_width,
                        y: row * grid.cell_height,
                        width: grid.cell_width,
                        height: grid.cell_height,
                        x_offset: 0.0,
                        y_offset: 0.0,
                        x_advance: adv,
                    },
                );
            }
        }
        for (k, g) in &doc.glyphs {
            if let Some(ch) = parse_glyph_key(k) {
                glyphs.insert(
                    ch,
                    BitmapGlyph {
                        x: g.x,
                        y: g.y,
                        width: g.width,
                        height: g.height,
                        x_offset: g.x_offset,
                        y_offset: g.y_offset,
                        x_advance: g.x_advance,
                    },
                );
            }
        }
        let line_height = doc.line_height.max(1.0);
        let base_size = doc.base_size.unwrap_or(line_height).max(1.0);
        let fallback_advance = glyphs
            .get(&' ')
            .map(|g| g.x_advance)
            .unwrap_or(base_size * 0.45);
        return Some(CpuFontData::Bitmap {
            tex_w,
            tex_h,
            rgba,
            tex_source: normalize_asset_source(&tex_rel_key),
            line_height,
            base_size,
            anti_alias: doc.anti_alias,
            glyphs,
            fallback_advance,
        });
    }
    if lower.ends_with(".fnt") {
        let raw = std::fs::read_to_string(&full).ok()?;
        let mut line_height: Option<f32> = None;
        let mut common_base: Option<f32> = None;
        let mut info_size: Option<f32> = None;
        let mut smooth_aa = true;
        let mut page0_file: Option<String> = None;
        let mut glyphs = HashMap::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("info ") {
                let kv = parse_bmfont_kv_tokens(trimmed);
                if let Some(sz) = kv.get("size").and_then(|s| s.parse::<f32>().ok())
                    && sz.is_finite()
                    && sz.abs() > 0.0
                {
                    info_size = Some(sz.abs());
                }
                if let Some(sm) = kv.get("smooth").and_then(|s| s.parse::<i32>().ok()) {
                    smooth_aa = sm != 0;
                }
                if let Some(aa) = kv.get("aa").and_then(|s| s.parse::<i32>().ok())
                    && aa == 0
                {
                    smooth_aa = false;
                }
            } else if trimmed.starts_with("common ") {
                let kv = parse_bmfont_kv_tokens(trimmed);
                if let Some(lh) = kv.get("lineHeight").and_then(|s| s.parse::<f32>().ok())
                    && lh.is_finite()
                    && lh > 0.0
                {
                    line_height = Some(lh);
                }
                if let Some(bs) = kv.get("base").and_then(|s| s.parse::<f32>().ok())
                    && bs.is_finite()
                    && bs > 0.0
                {
                    common_base = Some(bs);
                }
            } else if trimmed.starts_with("page ") {
                let kv = parse_bmfont_kv_tokens(trimmed);
                if kv.get("id").is_none_or(|id| id == "0")
                    && let Some(file) = kv.get("file")
                {
                    page0_file = Some(file.clone());
                }
            } else if trimmed.starts_with("char ") {
                let kv = parse_bmfont_kv_tokens(trimmed);
                if let (Some(id), Some(x), Some(y), Some(w), Some(h), Some(xadv)) = (
                    kv.get("id").and_then(|s| s.parse::<u32>().ok()),
                    kv.get("x").and_then(|s| s.parse::<u32>().ok()),
                    kv.get("y").and_then(|s| s.parse::<u32>().ok()),
                    kv.get("width").and_then(|s| s.parse::<u32>().ok()),
                    kv.get("height").and_then(|s| s.parse::<u32>().ok()),
                    kv.get("xadvance").and_then(|s| s.parse::<f32>().ok()),
                ) && let Some(ch) = char::from_u32(id)
                {
                    let xoff = kv
                        .get("xoffset")
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    let yoff = kv
                        .get("yoffset")
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    glyphs.insert(
                        ch,
                        BitmapGlyph {
                            x,
                            y,
                            width: w,
                            height: h,
                            x_offset: xoff,
                            y_offset: yoff,
                            x_advance: xadv,
                        },
                    );
                }
            }
        }
        let lh = line_height?;
        let page_file = page0_file?;
        let (tex_rel_key, tex_full) =
            resolve_font_texture_path(project_root, assets, font_rel, &page_file)?;
        let (tex_w, tex_h, rgba) = decode_image_rgba(&tex_full)?;
        let base_size = info_size.or(common_base).unwrap_or(lh).max(1.0);
        let fallback_advance = glyphs
            .get(&' ')
            .map(|g| g.x_advance)
            .unwrap_or(base_size * 0.45);
        return Some(CpuFontData::Bitmap {
            tex_w,
            tex_h,
            rgba,
            tex_source: normalize_asset_source(&tex_rel_key),
            line_height: lh,
            base_size,
            anti_alias: smooth_aa,
            glyphs,
            fallback_advance,
        });
    }
    None
}

struct FontAtlasPage {
    tex: wgpu::Texture,
    bg: wgpu::BindGroup,
    pixels: Vec<u8>,
    next_slot: u32,
    dirty: bool,
}

struct DynamicGlyphAtlas {
    pages: Vec<FontAtlasPage>,
    cache: HashMap<char, (usize, GlyphMetric)>,
    cluster_cache: HashMap<String, (usize, GlyphMetric)>,
    primary_font: Option<FontArc>,
    anti_alias: bool,
    disable_os_fonts: bool,
    ascii_metrics: Option<[GlyphMetric; GLYPH_COUNT]>,
    fallback_fonts: Vec<FontArc>,
}

struct BitmapFontGpu {
    _tex: wgpu::Texture,
    bg: wgpu::BindGroup,
}

fn load_fallback_fonts() -> Vec<ab_glyph::FontArc> {
    let mut out = Vec::new();
    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &[
            r"C:\Windows\Fonts\seguisym.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    } else {
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ]
    };
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path)
            && let Ok(font) = ab_glyph::FontArc::try_from_vec(bytes)
        {
            out.push(font);
        }
    }
    out
}

fn upload_font_page_mips(queue: &wgpu::Queue, tex: &wgpu::Texture, rgba: &[u8], mips: u32) {
    let mut cur_w = ATLAS_W;
    let mut cur_h = ATLAS_H;
    let mut cur_pixels = rgba.to_vec();
    for mip in 0..mips {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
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
        if mip + 1 < mips {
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
}

fn rasterize_glyph_with<F: Font>(
    font: &F,
    ch: char,
    ox: u32,
    oy: u32,
    scale: PxScale,
    anti_alias: bool,
    pixels: &mut [u8],
) -> Option<GlyphMetric> {
    let gid = font.glyph_id(ch);
    if gid.0 == 0 {
        return None;
    }
    let advance_em = font.as_scaled(scale).h_advance(gid) / TTF_BAKE_PX;
    let mut glyph = gid.with_scale(scale);
    glyph.position = ab_glyph::point(0.0, 0.0);
    let Some(outlined) = font.outline_glyph(glyph) else {
        return Some(GlyphMetric {
            advance_em,
            ..GlyphMetric::default()
        });
    };
    let bounds = outlined.px_bounds();
    let gw: f32 = bounds.width().max(1.0);
    let gh: f32 = bounds.height().max(1.0);
    let fit_scale = (54.0_f32 / gw).min(112.0_f32 / gh).min(1.0_f32);
    let x_pad = 4.0f32;
    let target_base_y = TTF_BASELINE_IN_CELL;
    outlined.draw(|gx, gy, cov| {
        let px_f = x_pad + gx as f32 * fit_scale;
        let py_f = target_base_y + (bounds.min.y + gy as f32) * fit_scale;
        let px = ox + (px_f.round().clamp(2.0, (CELL_W - 3) as f32) as u32);
        let py = oy + (py_f.round().clamp(2.0, (CELL_H - 3) as f32) as u32);
        let a = if anti_alias {
            (cov.clamp(0.0, 1.0) * 255.0).round() as u8
        } else if cov >= 0.5 {
            255
        } else {
            0
        };
        let off = ((py * ATLAS_W + px) * 4) as usize;
        pixels[off] = 255;
        pixels[off + 1] = 255;
        pixels[off + 2] = 255;
        pixels[off + 3] = pixels[off + 3].max(a);
    });
    let y_top = (target_base_y + bounds.min.y * fit_scale).clamp(2.0, (CELL_H - 3) as f32);
    Some(GlyphMetric {
        advance_em,
        offset_x_px: bounds.min.x * fit_scale - 0.5,
        offset_y_px: bounds.min.y * fit_scale - 0.5,
        tight_w_px: gw * fit_scale + 1.0,
        tight_h_px: gh * fit_scale + 1.0,
        uv0: [
            (ox as f32 + x_pad - 0.5) / ATLAS_W as f32,
            (oy as f32 + y_top - 0.5) / ATLAS_H as f32,
        ],
        uv1: [
            (ox as f32 + x_pad + gw * fit_scale + 0.5) / ATLAS_W as f32,
            (oy as f32 + y_top + gh * fit_scale + 0.5) / ATLAS_H as f32,
        ],
        drawable: true,
    })
}

fn upload_fallback_bitmap_to_cell(
    bm: &FallbackGlyphBitmap,
    ox: u32,
    oy: u32,
    pixels: &mut [u8],
) -> GlyphMetric {
    let gw = bm.width.max(1) as f32;
    let gh = bm.height.max(1) as f32;
    let fit_scale = (54.0_f32 / gw).min(112.0_f32 / gh).min(1.0_f32);
    let x_pad = 4.0f32;
    let target_base_y = TTF_BASELINE_IN_CELL;
    for gy in 0..bm.height {
        for gx in 0..bm.width {
            let a = bm.alpha[(gy * bm.width + gx) as usize];
            if a == 0 {
                continue;
            }
            let px_f = x_pad + gx as f32 * fit_scale;
            let py_f = target_base_y + (bm.offset_y_px + gy as f32) * fit_scale;
            let px = ox + (px_f.round().clamp(2.0, (CELL_W - 3) as f32) as u32);
            let py = oy + (py_f.round().clamp(2.0, (CELL_H - 3) as f32) as u32);
            let off = ((py * ATLAS_W + px) * 4) as usize;
            pixels[off] = 255;
            pixels[off + 1] = 255;
            pixels[off + 2] = 255;
            pixels[off + 3] = pixels[off + 3].max(a);
        }
    }
    let y_top = (target_base_y + bm.offset_y_px * fit_scale).clamp(2.0, (CELL_H - 3) as f32);
    GlyphMetric {
        advance_em: bm.advance_em,
        offset_x_px: bm.offset_x_px * fit_scale - 0.5,
        offset_y_px: bm.offset_y_px * fit_scale - 0.5,
        tight_w_px: gw * fit_scale + 1.0,
        tight_h_px: gh * fit_scale + 1.0,
        uv0: [
            (ox as f32 + x_pad - 0.5) / ATLAS_W as f32,
            (oy as f32 + y_top - 0.5) / ATLAS_H as f32,
        ],
        uv1: [
            (ox as f32 + x_pad + gw * fit_scale + 0.5) / ATLAS_W as f32,
            (oy as f32 + y_top + gh * fit_scale + 0.5) / ATLAS_H as f32,
        ],
        drawable: true,
    }
}

impl DynamicGlyphAtlas {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Self {
        let base_pixels = font_atlas_data().pixels.clone();
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ui-font-atlas-p0"),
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
        upload_font_page_mips(queue, &tex, &base_pixels, ATLAS_MIPS);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-ui-font-bg-p0"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        Self {
            pages: vec![FontAtlasPage {
                tex,
                bg,
                pixels: base_pixels,
                next_slot: GLYPH_COUNT as u32,
                dirty: false,
            }],
            cache: HashMap::new(),
            cluster_cache: HashMap::new(),
            primary_font: None,
            anti_alias: true,
            disable_os_fonts: false,
            ascii_metrics: None,
            fallback_fonts: load_fallback_fonts(),
        }
    }

    fn from_font(
        font: FontArc,
        anti_alias: bool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Self {
        let mut pixels = vec![0u8; (ATLAS_W * ATLAS_H * 4) as usize];
        let mut metrics = [GlyphMetric::default(); GLYPH_COUNT];
        let scale = PxScale::from(TTF_BAKE_PX);
        let scaled = font.as_scaled(scale);
        for code in 0x20u32..=0x7Eu32 {
            let Some(ch) = char::from_u32(code) else {
                continue;
            };
            let idx = (code - 0x20) as usize;
            let ox = ((idx as u32) % ATLAS_COLS) * CELL_W;
            let oy = ((idx as u32) / ATLAS_COLS) * CELL_H;
            if let Some(m) = rasterize_glyph_with(&font, ch, ox, oy, scale, anti_alias, &mut pixels)
            {
                metrics[idx] = m;
            } else {
                metrics[idx].advance_em = scaled.h_advance(font.glyph_id(ch)) / TTF_BAKE_PX;
            }
        }
        let mips = if anti_alias { ATLAS_MIPS } else { 1 };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ui-custom-font-p0"),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        upload_font_page_mips(queue, &tex, &pixels, mips);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-ui-custom-font-bg-p0"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        Self {
            pages: vec![FontAtlasPage {
                tex,
                bg,
                pixels,
                next_slot: GLYPH_COUNT as u32,
                dirty: false,
            }],
            cache: HashMap::new(),
            cluster_cache: HashMap::new(),
            primary_font: Some(font),
            anti_alias,
            disable_os_fonts: false,
            ascii_metrics: Some(metrics),
            fallback_fonts: load_fallback_fonts(),
        }
    }

    fn alloc_page(
        &mut self,
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> usize {
        let idx = self.pages.len();
        let pixels = vec![0u8; (ATLAS_W * ATLAS_H * 4) as usize];
        let mips = if self.anti_alias { ATLAS_MIPS } else { 1 };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-ui-font-atlas-page"),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zulvox-ui-font-bg-page"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        self.pages.push(FontAtlasPage {
            tex,
            bg,
            pixels,
            next_slot: 0,
            dirty: true,
        });
        idx
    }

    fn set_disable_os_fonts(&mut self, disable: bool) {
        if self.disable_os_fonts != disable {
            self.disable_os_fonts = disable;
            self.cache.clear();
            self.cluster_cache.clear();
        }
    }

    fn alloc_slot(
        &mut self,
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> (usize, u32) {
        let page_idx = if self
            .pages
            .last()
            .is_some_and(|p| p.next_slot < ATLAS_SLOTS_PER_PAGE)
        {
            self.pages.len() - 1
        } else {
            self.alloc_page(device, bgl, sampler)
        };
        let slot = self.pages[page_idx].next_slot;
        self.pages[page_idx].next_slot += 1;
        (page_idx, slot)
    }

    fn get_or_rasterize_cluster(
        &mut self,
        ch: char,
        cluster: &str,
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> (usize, GlyphMetric) {
        let is_multi_emoji = cluster.chars().count() > 1
            && (cluster.contains('\u{200D}')
                || (0x1F1E6..=0x1F1FF).contains(&(ch as u32))
                || (ch as u32) >= 0x1F000);
        if is_multi_emoji {
            if let Some(&hit) = self.cluster_cache.get(cluster) {
                return hit;
            }
            let (page_idx, slot) = self.alloc_slot(device, bgl, sampler);
            let ox = (slot % ATLAS_COLS) * CELL_W;
            let oy = (slot / ATLAS_COLS) * CELL_H;
            let anti_alias = self.anti_alias;
            let page_pixels = &mut self.pages[page_idx].pixels;
            let mut metric = rasterize_cluster_fallback(cluster, ch, anti_alias)
                .map(|bm| upload_fallback_bitmap_to_cell(&bm, ox, oy, page_pixels));
            if metric.is_none() {
                let noto = FontRef::try_from_slice(epaint_default_fonts::NOTO_EMOJI_REGULAR)
                    .expect("embedded NOTO_EMOJI_REGULAR must parse");
                metric = rasterize_glyph_with(
                    &noto,
                    ch,
                    ox,
                    oy,
                    PxScale::from(TTF_BAKE_PX),
                    anti_alias,
                    page_pixels,
                );
            }
            let mut final_metric =
                metric.unwrap_or_else(|| font_atlas_data().metrics[(b'?' - 0x20) as usize]);
            if self.primary_font.is_none() {
                final_metric.advance_em = builtin_glyph_advance_em(ch, cluster);
            }
            self.pages[page_idx].dirty = true;
            self.cluster_cache
                .insert(cluster.to_string(), (page_idx, final_metric));
            return (page_idx, final_metric);
        }
        self.get_or_rasterize(ch, device, bgl, sampler)
    }

    fn get_or_rasterize(
        &mut self,
        ch: char,
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> (usize, GlyphMetric) {
        let code = ch as u32;
        if (0x20..=0x7E).contains(&code) {
            if let Some(ref metrics) = self.ascii_metrics {
                return (0, metrics[(code - 0x20) as usize]);
            }
            return (0, font_atlas_data().metrics[(code - 0x20) as usize]);
        }
        if let Some(&hit) = self.cache.get(&ch) {
            return hit;
        }
        let (page_idx, slot) = self.alloc_slot(device, bgl, sampler);
        let ox = (slot % ATLAS_COLS) * CELL_W;
        let oy = (slot / ATLAS_COLS) * CELL_H;
        let scale = PxScale::from(TTF_BAKE_PX);
        let anti_alias = self.anti_alias;

        let mut metric = None;
        {
            let page_pixels = &mut self.pages[page_idx].pixels;
            if let Some(ref pf) = self.primary_font {
                if let Some(m) =
                    rasterize_glyph_with(pf, ch, ox, oy, scale, anti_alias, page_pixels)
                {
                    metric = Some(m);
                }
            } else {
                let embedded = FontRef::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT)
                    .expect("embedded UBUNTU_LIGHT TTF font must parse");
                if let Some(m) =
                    rasterize_glyph_with(&embedded, ch, ox, oy, scale, anti_alias, page_pixels)
                {
                    metric = Some(m);
                }
            }
            if metric.is_none() {
                let hack = FontRef::try_from_slice(epaint_default_fonts::HACK_REGULAR)
                    .expect("embedded HACK_REGULAR TTF font must parse");
                if let Some(m) =
                    rasterize_glyph_with(&hack, ch, ox, oy, scale, anti_alias, page_pixels)
                {
                    metric = Some(m);
                }
            }
            if metric.is_none() {
                let noto = FontRef::try_from_slice(epaint_default_fonts::NOTO_EMOJI_REGULAR)
                    .expect("embedded NOTO_EMOJI_REGULAR TTF font must parse");
                if let Some(m) =
                    rasterize_glyph_with(&noto, ch, ox, oy, scale, anti_alias, page_pixels)
                {
                    metric = Some(m);
                }
            }
            if metric.is_none()
                && let Some(bm) = rasterize_fallback_glyph(ch, anti_alias)
            {
                metric = Some(upload_fallback_bitmap_to_cell(&bm, ox, oy, page_pixels));
            }
            if metric.is_none() && !self.disable_os_fonts {
                for fb in &self.fallback_fonts {
                    if let Some(m) =
                        rasterize_glyph_with(fb, ch, ox, oy, scale, anti_alias, page_pixels)
                    {
                        metric = Some(m);
                        break;
                    }
                }
            }
        }
        let fallback_q = self
            .ascii_metrics
            .as_ref()
            .map(|m| m[(b'?' - 0x20) as usize])
            .unwrap_or_else(|| font_atlas_data().metrics[(b'?' - 0x20) as usize]);
        let mut final_metric = metric.unwrap_or(fallback_q);
        if self.primary_font.is_none() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            final_metric.advance_em = builtin_glyph_advance_em(ch, s);
        }
        self.pages[page_idx].dirty = true;
        self.cache.insert(ch, (page_idx, final_metric));
        (page_idx, final_metric)
    }

    fn flush_dirty(&mut self, queue: &wgpu::Queue) {
        let mips = if self.anti_alias { ATLAS_MIPS } else { 1 };
        for page in &mut self.pages {
            if page.dirty {
                upload_font_page_mips(queue, &page.tex, &page.pixels, mips);
                page.dirty = false;
            }
        }
    }

    fn approx_cpu_bytes(&self) -> u64 {
        self.pages.iter().map(|p| p.pixels.len() as u64).sum()
    }

    fn approx_gpu_bytes(&self) -> u64 {
        let per_page = u64::from(ATLAS_W) * u64::from(ATLAS_H) * 4;
        let mips_factor = if self.anti_alias { 131 } else { 100 }; // ~1.31x for 3 mips
        (self.pages.len() as u64) * per_page * mips_factor / 100
    }
}

#[allow(clippy::too_many_arguments)]
fn push_nine_slice_quads(
    verts: &mut Vec<UiVertex>,
    indices: &mut Vec<u32>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    tex_w: f32,
    tex_h: f32,
    slice: [f32; 4], // [top, right, bottom, left] matching UiStyle.slice CSS order
    color: [f32; 4],
    mode: f32,
    aa_width: f32,
) {
    let st = slice[0].max(0.0).min(h * 0.5);
    let sr = slice[1].max(0.0).min(w * 0.5);
    let sb = slice[2].max(0.0).min(h * 0.5);
    let sl = slice[3].max(0.0).min(w * 0.5);
    let tw = tex_w.max(1.0);
    let th = tex_h.max(1.0);
    let ut = (slice[0].max(0.0) / th).clamp(0.0, 0.5);
    let ur = (1.0 - slice[1].max(0.0) / tw).clamp(0.5, 1.0);
    let ub = (1.0 - slice[2].max(0.0) / th).clamp(0.5, 1.0);
    let ul = (slice[3].max(0.0) / tw).clamp(0.0, 0.5);
    let xs = [x, x + sl, x + w - sr, x + w];
    let ys = [y, y + st, y + h - sb, y + h];
    let us = [0.0, ul, ur, 1.0];
    let vs = [0.0, ut, ub, 1.0];
    for row in 0..3 {
        for col in 0..3 {
            let qw = xs[col + 1] - xs[col];
            let qh = ys[row + 1] - ys[row];
            if qw > 0.0 && qh > 0.0 {
                push_quad(
                    verts,
                    indices,
                    QuadSpec {
                        x: xs[col],
                        y: ys[row],
                        w: qw,
                        h: qh,
                        uv0: [us[col], vs[row]],
                        uv1: [us[col + 1], vs[row + 1]],
                        color,
                        border_color: [0.0; 4],
                        border_width: 0.0,
                        border_radius: 0.0,
                        mode,
                        aa_width,
                    },
                );
            }
        }
    }
}

fn push_batch_quad(draws: &mut Vec<UiDrawBatch>, bind: UiBindTarget, q: QuadSpec) {
    if q.w <= 0.0 || q.h <= 0.0 {
        return;
    }
    if let Some(last) = draws.last_mut()
        && last.bind == bind
    {
        push_quad(&mut last.verts, &mut last.indices, q);
        return;
    }
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    push_quad(&mut verts, &mut indices, q);
    draws.push(UiDrawBatch {
        bind,
        verts,
        indices,
    });
}

fn push_flat_quad(draws: &mut Vec<UiDrawBatch>, q: QuadSpec) {
    if q.w <= 0.0 || q.h <= 0.0 {
        return;
    }
    if let Some(last) = draws.last_mut() {
        push_quad(&mut last.verts, &mut last.indices, q);
        return;
    }
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    push_quad(&mut verts, &mut indices, q);
    draws.push(UiDrawBatch {
        bind: UiBindTarget::DefaultFont {
            page: 0,
            anti_alias: true,
        },
        verts,
        indices,
    });
}

struct UiFontRenderCtx<'a> {
    font_library: &'a UiFontLibrary,
    default_atlas: &'a mut DynamicGlyphAtlas,
    custom_ttf: &'a mut HashMap<(String, bool), DynamicGlyphAtlas>,
    bitmap_gpu: &'a mut HashMap<(String, bool), BitmapFontGpu>,
    residency: &'a mut AssetResidencyTracker,
    bitmap_font_deps: &'a mut HashMap<String, String>,
    frame: u64,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    bgl: &'a wgpu::BindGroupLayout,
    linear_sampler: &'a wgpu::Sampler,
    nearest_sampler: &'a wgpu::Sampler,
}

#[allow(clippy::too_many_arguments)]
fn push_text_unified(
    draws: &mut Vec<UiDrawBatch>,
    text: &str,
    node: &ComputedUiNode,
    padding: [f32; 4],
    color: [f32; 4],
    centered: bool,
    mut font_ctx: Option<&mut UiFontRenderCtx<'_>>,
) {
    if text.is_empty() {
        return;
    }
    let fs = if node.font_size.is_finite() && node.font_size > 0.0 {
        node.font_size
    } else {
        16.0
    };
    let bw = node.border_width.max(0.0);
    let inner_x = node.x + bw;
    let inner_y = node.y + bw;
    let inner_w = (node.width - 2.0 * bw).max(0.0);
    let inner_h = (node.height - 2.0 * bw).max(0.0);
    let line_start_x = |line_w: f32, dir: TextDirection| -> f32 {
        if centered {
            inner_x + (inner_w - line_w) * 0.5
        } else if dir == TextDirection::Rtl {
            inner_x + (inner_w - padding[1].max(0.0) - line_w).max(padding[3].max(0.0))
        } else {
            inner_x + padding[3].max(0.0)
        }
    };

    if let Some(ref mut fc) = font_ctx {
        if let Some(ref font_ref) = node.font_asset
            && let Some((base_typed_key, cpu_font)) = fc.font_library.resolve_font(font_ref)
        {
            match cpu_font {
                CpuFontData::Bitmap {
                    tex_w,
                    tex_h,
                    rgba,
                    tex_source,
                    line_height,
                    base_size,
                    anti_alias: doc_aa,
                    glyphs,
                    fallback_advance,
                    ..
                } => {
                    let eff_aa = node.font_anti_alias.unwrap_or(doc_aa);
                    let mut typed_key = base_typed_key;
                    let mut opt_bytes = Vec::with_capacity(2 + tex_source.len());
                    opt_bytes.push(u8::from(eff_aa));
                    opt_bytes.push(1);
                    opt_bytes.extend_from_slice(tex_source.as_bytes());
                    typed_key.import_options = hash_import_options(&opt_bytes);
                    let resolved_key = typed_key.to_cache_id();
                    let cache_key = (resolved_key.clone(), eff_aa);
                    if !fc.bitmap_gpu.contains_key(&cache_key) {
                        let tex = fc.device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("zulvox-ui-bitmap-font"),
                            size: wgpu::Extent3d {
                                width: tex_w.max(1),
                                height: tex_h.max(1),
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba8UnormSrgb,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING
                                | wgpu::TextureUsages::COPY_DST,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });
                        fc.queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            &rgba,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(tex_w * 4),
                                rows_per_image: Some(tex_h),
                            },
                            wgpu::Extent3d {
                                width: tex_w.max(1),
                                height: tex_h.max(1),
                                depth_or_array_layers: 1,
                            },
                        );
                        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                        let sampler = if eff_aa {
                            fc.linear_sampler
                        } else {
                            fc.nearest_sampler
                        };
                        let bg = fc.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("zulvox-ui-bitmap-font-bg"),
                            layout: fc.bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(&view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::Sampler(sampler),
                                },
                            ],
                        });
                        fc.bitmap_gpu
                            .insert(cache_key.clone(), BitmapFontGpu { _tex: tex, bg });
                        fc.bitmap_font_deps.insert(resolved_key.clone(), tex_source);
                        let gpu_bytes = u64::from(tex_w.max(1)) * u64::from(tex_h.max(1)) * 4;
                        fc.residency.mark_resident(
                            typed_key,
                            rgba.len() as u64,
                            gpu_bytes,
                            fc.frame,
                        );
                    } else {
                        fc.residency.touch(&typed_key, fc.frame);
                    }
                    let base = if base_size > 0.0 {
                        base_size
                    } else {
                        line_height.max(1.0)
                    };
                    let scale = fs / base;
                    let line_h = line_height * scale;
                    let shaped = shape_and_measure_text_with_provider(
                        text,
                        fs,
                        Some(line_h),
                        &mut |ch, _cluster| {
                            let adv = glyphs
                                .get(&ch)
                                .map(|g| g.x_advance)
                                .or_else(|| glyphs.get(&' ').map(|g| g.x_advance))
                                .unwrap_or(fallback_advance);
                            adv / base
                        },
                    );
                    let start_y = if centered {
                        inner_y + (inner_h - shaped.height_px) * 0.5
                    } else {
                        inner_y + padding[0].max(0.0)
                    };
                    let tw = tex_w.max(1) as f32;
                    let th = tex_h.max(1) as f32;
                    let bind = UiBindTarget::BitmapFont {
                        key: resolved_key,
                        anti_alias: eff_aa,
                    };
                    for (li, line) in shaped.lines.iter().enumerate() {
                        let start_x = line_start_x(line.width_px, line.base_direction);
                        let line_top = start_y + li as f32 * line.height_px;
                        for sg in &line.glyphs {
                            if let Some(g) = glyphs.get(&sg.glyph_char)
                                && g.width > 0
                                && g.height > 0
                            {
                                let q = QuadSpec {
                                    x: start_x + sg.x_px + g.x_offset * scale,
                                    y: line_top + g.y_offset * scale,
                                    w: g.width as f32 * scale,
                                    h: g.height as f32 * scale,
                                    uv0: [g.x as f32 / tw, g.y as f32 / th],
                                    uv1: [
                                        (g.x + g.width) as f32 / tw,
                                        (g.y + g.height) as f32 / th,
                                    ],
                                    color,
                                    border_color: [0.0; 4],
                                    border_width: 0.0,
                                    border_radius: 0.0,
                                    mode: 2.0,
                                    aa_width: 0.0,
                                };
                                push_batch_quad(draws, bind.clone(), q);
                            }
                        }
                    }
                    return;
                }
                CpuFontData::Ttf { font } => {
                    let eff_aa = node.font_anti_alias.unwrap_or(true);
                    let mut typed_key = base_typed_key;
                    typed_key.import_options = hash_import_options(&[u8::from(eff_aa), 2]);
                    let resolved_key = typed_key.to_cache_id();
                    let cache_key = (resolved_key.clone(), eff_aa);
                    let sampler = if eff_aa {
                        fc.linear_sampler
                    } else {
                        fc.nearest_sampler
                    };
                    let mut newly_created = false;
                    let disable_os = fc.default_atlas.disable_os_fonts;
                    let atlas_dyn = fc.custom_ttf.entry(cache_key).or_insert_with(|| {
                        newly_created = true;
                        let mut a = DynamicGlyphAtlas::from_font(
                            font.clone(),
                            eff_aa,
                            fc.device,
                            fc.queue,
                            fc.bgl,
                            sampler,
                        );
                        a.disable_os_fonts = disable_os;
                        a
                    });
                    atlas_dyn.set_disable_os_fonts(disable_os);
                    if newly_created {
                        fc.residency.mark_resident(
                            typed_key.clone(),
                            atlas_dyn.approx_cpu_bytes(),
                            atlas_dyn.approx_gpu_bytes(),
                            fc.frame,
                        );
                    } else {
                        fc.residency.touch(&typed_key, fc.frame);
                    }
                    let scaled = font.as_scaled(PxScale::from(TTF_BAKE_PX));
                    let shaped =
                        shape_and_measure_text_with_provider(text, fs, None, &mut |ch, cluster| {
                            let gid = font.glyph_id(ch);
                            if gid.0 != 0 {
                                scaled.h_advance(gid) / TTF_BAKE_PX
                            } else {
                                builtin_glyph_advance_em(ch, cluster)
                            }
                        });
                    let start_y = if centered {
                        inner_y + (inner_h - shaped.height_px) * 0.5
                    } else {
                        inner_y + padding[0].max(0.0)
                    };
                    let bake_s = fs / TTF_BAKE_PX;
                    for (li, line) in shaped.lines.iter().enumerate() {
                        let start_x = line_start_x(line.width_px, line.base_direction);
                        let cy = start_y + li as f32 * line.height_px + (line.height_px - fs) * 0.5;
                        let baseline_y = cy + fs * 0.80;
                        for sg in &line.glyphs {
                            let code = sg.glyph_char as u32;
                            if code < 0x20 {
                                continue;
                            }
                            let (page_idx, metric) = atlas_dyn.get_or_rasterize_cluster(
                                sg.glyph_char,
                                &sg.cluster,
                                fc.device,
                                fc.bgl,
                                sampler,
                            );
                            if metric.drawable && code != 0x20 {
                                let q = QuadSpec {
                                    x: start_x + sg.x_px + metric.offset_x_px * bake_s,
                                    y: baseline_y + metric.offset_y_px * bake_s,
                                    w: metric.tight_w_px * bake_s,
                                    h: metric.tight_h_px * bake_s,
                                    uv0: metric.uv0,
                                    uv1: metric.uv1,
                                    color,
                                    border_color: [0.0; 4],
                                    border_width: 0.0,
                                    border_radius: 0.0,
                                    mode: 1.0,
                                    aa_width: 0.75,
                                };
                                push_batch_quad(
                                    draws,
                                    UiBindTarget::CustomTtf {
                                        key: resolved_key.clone(),
                                        anti_alias: eff_aa,
                                        page: page_idx,
                                    },
                                    q,
                                );
                            }
                            for &mk in &sg.combining_marks {
                                let (mk_page, mk_metric) =
                                    atlas_dyn.get_or_rasterize(mk, fc.device, fc.bgl, sampler);
                                if mk_metric.drawable {
                                    let mk_w = mk_metric.tight_w_px * bake_s;
                                    let mk_x = start_x + sg.x_px + (sg.advance_px - mk_w) * 0.5;
                                    let q = QuadSpec {
                                        x: mk_x,
                                        y: baseline_y + mk_metric.offset_y_px * bake_s,
                                        w: mk_w,
                                        h: mk_metric.tight_h_px * bake_s,
                                        uv0: mk_metric.uv0,
                                        uv1: mk_metric.uv1,
                                        color,
                                        border_color: [0.0; 4],
                                        border_width: 0.0,
                                        border_radius: 0.0,
                                        mode: 1.0,
                                        aa_width: 0.75,
                                    };
                                    push_batch_quad(
                                        draws,
                                        UiBindTarget::CustomTtf {
                                            key: resolved_key.clone(),
                                            anti_alias: eff_aa,
                                            page: mk_page,
                                        },
                                        q,
                                    );
                                }
                            }
                        }
                    }
                    return;
                }
            }
        }

        // Default embedded UBUNTU_LIGHT + bundled fallback stack via shared shaping pipeline.
        let shaped = shape_and_measure_text(text, fs);
        let eff_aa = node.font_anti_alias.unwrap_or(true);
        let start_y = if centered {
            inner_y + (inner_h - shaped.height_px) * 0.5
        } else {
            inner_y + padding[0].max(0.0)
        };
        let bake_s = fs / TTF_BAKE_PX;
        if !eff_aa {
            let cache_key = ("__default_ubuntu__".to_string(), false);
            let sampler = fc.nearest_sampler;
            let disable_os = fc.default_atlas.disable_os_fonts;
            let atlas_dyn = fc.custom_ttf.entry(cache_key).or_insert_with(|| {
                let embedded = FontArc::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT)
                    .expect("embedded UBUNTU_LIGHT TTF font must parse");
                let mut a = DynamicGlyphAtlas::from_font(
                    embedded, false, fc.device, fc.queue, fc.bgl, sampler,
                );
                a.disable_os_fonts = disable_os;
                a
            });
            atlas_dyn.set_disable_os_fonts(disable_os);
            for (li, line) in shaped.lines.iter().enumerate() {
                let start_x = line_start_x(line.width_px, line.base_direction);
                let cy = start_y + li as f32 * line.height_px + (line.height_px - fs) * 0.5;
                let baseline_y = cy + fs * 0.80;
                for sg in &line.glyphs {
                    let code = sg.glyph_char as u32;
                    if code < 0x20 {
                        continue;
                    }
                    let (page_idx, metric) = atlas_dyn.get_or_rasterize_cluster(
                        sg.glyph_char,
                        &sg.cluster,
                        fc.device,
                        fc.bgl,
                        sampler,
                    );
                    if metric.drawable && code != 0x20 {
                        let q = QuadSpec {
                            x: start_x + sg.x_px + metric.offset_x_px * bake_s,
                            y: baseline_y + metric.offset_y_px * bake_s,
                            w: metric.tight_w_px * bake_s,
                            h: metric.tight_h_px * bake_s,
                            uv0: metric.uv0,
                            uv1: metric.uv1,
                            color,
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: 0.0,
                            mode: 1.0,
                            aa_width: 0.75,
                        };
                        push_batch_quad(
                            draws,
                            UiBindTarget::CustomTtf {
                                key: "__default_ubuntu__".to_string(),
                                anti_alias: false,
                                page: page_idx,
                            },
                            q,
                        );
                    }
                    for &mk in &sg.combining_marks {
                        let (mk_page, mk_metric) =
                            atlas_dyn.get_or_rasterize(mk, fc.device, fc.bgl, sampler);
                        if mk_metric.drawable {
                            let mk_w = mk_metric.tight_w_px * bake_s;
                            let mk_x = start_x + sg.x_px + (sg.advance_px - mk_w) * 0.5;
                            let q = QuadSpec {
                                x: mk_x,
                                y: baseline_y + mk_metric.offset_y_px * bake_s,
                                w: mk_w,
                                h: mk_metric.tight_h_px * bake_s,
                                uv0: mk_metric.uv0,
                                uv1: mk_metric.uv1,
                                color,
                                border_color: [0.0; 4],
                                border_width: 0.0,
                                border_radius: 0.0,
                                mode: 1.0,
                                aa_width: 0.75,
                            };
                            push_batch_quad(
                                draws,
                                UiBindTarget::CustomTtf {
                                    key: "__default_ubuntu__".to_string(),
                                    anti_alias: false,
                                    page: mk_page,
                                },
                                q,
                            );
                        }
                    }
                }
            }
            return;
        }

        for (li, line) in shaped.lines.iter().enumerate() {
            let start_x = line_start_x(line.width_px, line.base_direction);
            let cy = start_y + li as f32 * line.height_px + (line.height_px - fs) * 0.5;
            let baseline_y = cy + fs * 0.80;
            for sg in &line.glyphs {
                let code = sg.glyph_char as u32;
                if code < 0x20 {
                    continue;
                }
                let (page_idx, metric) = fc.default_atlas.get_or_rasterize_cluster(
                    sg.glyph_char,
                    &sg.cluster,
                    fc.device,
                    fc.bgl,
                    fc.linear_sampler,
                );
                if metric.drawable && code != 0x20 {
                    let q = QuadSpec {
                        x: start_x + sg.x_px + metric.offset_x_px * bake_s,
                        y: baseline_y + metric.offset_y_px * bake_s,
                        w: metric.tight_w_px * bake_s,
                        h: metric.tight_h_px * bake_s,
                        uv0: metric.uv0,
                        uv1: metric.uv1,
                        color,
                        border_color: [0.0; 4],
                        border_width: 0.0,
                        border_radius: 0.0,
                        mode: 1.0,
                        aa_width: 0.75,
                    };
                    push_batch_quad(
                        draws,
                        UiBindTarget::DefaultFont {
                            page: page_idx,
                            anti_alias: true,
                        },
                        q,
                    );
                }
                for &mk in &sg.combining_marks {
                    let (mk_page, mk_metric) =
                        fc.default_atlas
                            .get_or_rasterize(mk, fc.device, fc.bgl, fc.linear_sampler);
                    if mk_metric.drawable {
                        let mk_w = mk_metric.tight_w_px * bake_s;
                        let mk_x = start_x + sg.x_px + (sg.advance_px - mk_w) * 0.5;
                        let q = QuadSpec {
                            x: mk_x,
                            y: baseline_y + mk_metric.offset_y_px * bake_s,
                            w: mk_w,
                            h: mk_metric.tight_h_px * bake_s,
                            uv0: mk_metric.uv0,
                            uv1: mk_metric.uv1,
                            color,
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: 0.0,
                            mode: 1.0,
                            aa_width: 0.75,
                        };
                        push_batch_quad(
                            draws,
                            UiBindTarget::DefaultFont {
                                page: mk_page,
                                anti_alias: true,
                            },
                            q,
                        );
                    }
                }
            }
        }
        return;
    }

    // Headless unit-test fallback (no GPU device).
    let atlas = font_atlas_data();
    let shaped = shape_and_measure_text(text, fs);
    let start_y = if centered {
        inner_y + (inner_h - shaped.height_px) * 0.5
    } else {
        inner_y + padding[0].max(0.0)
    };
    let bake_s = fs / TTF_BAKE_PX;
    for (li, line) in shaped.lines.iter().enumerate() {
        let start_x = line_start_x(line.width_px, line.base_direction);
        let cy = start_y + li as f32 * line.height_px + (line.height_px - fs) * 0.5;
        let baseline_y = cy + fs * 0.80;
        for sg in &line.glyphs {
            let code = sg.glyph_char as u32;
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
                let q = QuadSpec {
                    x: start_x + sg.x_px + metric.offset_x_px * bake_s,
                    y: baseline_y + metric.offset_y_px * bake_s,
                    w: metric.tight_w_px * bake_s,
                    h: metric.tight_h_px * bake_s,
                    uv0: metric.uv0,
                    uv1: metric.uv1,
                    color,
                    border_color: [0.0; 4],
                    border_width: 0.0,
                    border_radius: 0.0,
                    mode: 1.0,
                    aa_width: 0.75,
                };
                push_batch_quad(
                    draws,
                    UiBindTarget::DefaultFont {
                        page: 0,
                        anti_alias: true,
                    },
                    q,
                );
            }
        }
    }
}

#[cfg(test)]
fn push_text(
    verts: &mut Vec<UiVertex>,
    indices: &mut Vec<u32>,
    text: &str,
    node: &ComputedUiNode,
    padding: [f32; 4],
    color: [f32; 4],
    centered: bool,
) {
    let mut draws = Vec::new();
    push_text_unified(&mut draws, text, node, padding, color, centered, None);
    for b in draws {
        let base = verts.len() as u32;
        verts.extend(b.verts);
        indices.extend(b.indices.into_iter().map(|i| i + base));
    }
}

fn effective_node_padding(style: &zulvox_contract::UiStyle) -> [f32; 4] {
    let raw_pad = style.padding.unwrap_or([0.0; 4]);
    let mut pad = [0.0; 4];
    for i in 0..4 {
        pad[i] = if raw_pad[i].is_finite() {
            raw_pad[i].max(0.0)
        } else {
            0.0
        };
    }
    if style.slice_insets_content == Some(true)
        && let Some(slice) = style.slice
    {
        for i in 0..4 {
            let s = if slice[i].is_finite() {
                slice[i].max(0.0)
            } else {
                0.0
            };
            pad[i] = pad[i].max(s);
        }
    }
    pad
}

fn collect_paddings(node: &UiNode, out: &mut Vec<[f32; 4]>) {
    out.push(effective_node_padding(&node.style));
    for child in &node.children {
        collect_paddings(child, out);
    }
}

/// Per-node render-time CSS transition state interpolated smoothly over `render_dt` (`v2.4.0`).
#[derive(Debug, Clone)]
struct NodeTransitionState {
    opacity: f32,
    offset_x: f32,
    offset_y: f32,
    bg_srgb: Option<[f32; 4]>,
    fg_srgb: Option<[f32; 4]>,
}

fn lerp_f32(a: f32, b: f32, alpha: f32) -> f32 {
    a + (b - a) * alpha
}

fn lerp_rgba(a: [f32; 4], b: [f32; 4], alpha: f32) -> [f32; 4] {
    [
        lerp_f32(a[0], b[0], alpha),
        lerp_f32(a[1], b[1], alpha),
        lerp_f32(a[2], b[2], alpha),
        lerp_f32(a[3], b[3], alpha),
    ]
}

fn transition_alpha(
    transitions: &[zulvox_contract::UiTransitionSpec],
    prop: &str,
    dt_ms: f32,
) -> f32 {
    let Some(spec) = transitions
        .iter()
        .find(|t| t.property == prop || t.property == "all")
    else {
        return 1.0;
    };
    if spec.duration_ms <= 0.5 || dt_ms <= 0.0 {
        return 1.0;
    }
    let ratio = (dt_ms / spec.duration_ms).clamp(0.0, 1.0);
    // Smooth exponential approach tuned so ~95% completes inside duration_ms.
    1.0 - (-3.5 * ratio).exp()
}

type ClippedQuad = (f32, f32, f32, f32, [f32; 2], [f32; 2]);

fn clip_quad_to_rect(
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    uv0: [f32; 2],
    uv1: [f32; 2],
    clip: Option<[f32; 4]>,
) -> Option<ClippedQuad> {
    let Some(c) = clip else {
        return Some((x, y, w, h, uv0, uv1));
    };
    let nx0 = x.max(c[0]);
    let ny0 = y.max(c[1]);
    let nx1 = (x + w).min(c[0] + c[2]);
    let ny1 = (y + h).min(c[1] + c[3]);
    if nx1 <= nx0 || ny1 <= ny0 || w <= 0.0 || h <= 0.0 {
        return None;
    }
    let tx0 = (nx0 - x) / w;
    let ty0 = (ny0 - y) / h;
    let tx1 = (nx1 - x) / w;
    let ty1 = (ny1 - y) / h;
    Some((
        nx0,
        ny0,
        nx1 - nx0,
        ny1 - ny0,
        [lerp_f32(uv0[0], uv1[0], tx0), lerp_f32(uv0[1], uv1[1], ty0)],
        [lerp_f32(uv0[0], uv1[0], tx1), lerp_f32(uv0[1], uv1[1], ty1)],
    ))
}

struct UiImageCtx<'a> {
    project_root: Option<&'a std::path::Path>,
    project_generation: u64,
    frame: u64,
    assets: Option<&'a BTreeMap<String, zulvox_contract::AssetDecl>>,
    cache: &'a mut HashMap<String, UiImageTex>,
    residency: &'a mut AssetResidencyTracker,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    bgl: &'a wgpu::BindGroupLayout,
    linear_sampler: &'a wgpu::Sampler,
    nearest_sampler: &'a wgpu::Sampler,
}

fn ensure_ui_image(ctx: &mut UiImageCtx<'_>, raw_ref: &str) -> Option<(String, u32, u32)> {
    let rel = ctx
        .assets
        .and_then(|a| a.get(raw_ref))
        .map(|d| d.path.as_str())
        .unwrap_or(raw_ref);
    let resolved_source = normalize_asset_source(rel);
    if !is_safe_cache_rel_path(&resolved_source) {
        return None;
    }
    let dep_rev = ctx.residency.dependency_revision(&resolved_source);
    let typed_key = TypedAssetKey::new(
        ctx.project_generation,
        AssetCacheKind::UiImage,
        &resolved_source,
        0,
        dep_rev,
    );
    let cache_id = typed_key.to_cache_id();
    if let Some(entry) = ctx.cache.get(&cache_id) {
        ctx.residency.touch(&typed_key, ctx.frame);
        return Some((cache_id, entry.width, entry.height));
    }
    if !ctx.residency.can_attempt(&typed_key, ctx.frame) {
        return None;
    }
    let root = ctx.project_root?;
    let full = root.join(&resolved_source);
    let bytes = match std::fs::read(&full) {
        Ok(b) => b,
        Err(e) => {
            ctx.residency
                .mark_failed(typed_key, e.to_string(), ctx.frame);
            return None;
        }
    };
    let (w, h, rgba) = if crate::ktx2::is_ktx2_path(&full) || crate::ktx2::is_ktx2_bytes(&bytes) {
        let img = match crate::ktx2::parse_ktx2(&bytes) {
            Ok(i) => i,
            Err(e) => {
                ctx.residency.mark_failed(typed_key, e, ctx.frame);
                return None;
            }
        };
        match crate::ktx2::decode_ktx2_level0_to_rgba(&img) {
            Ok(d) => d,
            Err(e) => {
                ctx.residency.mark_failed(typed_key, e, ctx.frame);
                return None;
            }
        }
    } else {
        let img = match image::load_from_memory(&bytes) {
            Ok(i) => i,
            Err(e) => {
                ctx.residency
                    .mark_failed(typed_key, e.to_string(), ctx.frame);
                return None;
            }
        };
        let rgba8 = img.to_rgba8();
        let (iw, ih) = rgba8.dimensions();
        (iw, ih, rgba8.into_raw())
    };
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("zulvox-ui-image"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let bg_linear = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("zulvox-ui-image-bg-linear"),
        layout: ctx.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(ctx.linear_sampler),
            },
        ],
    });
    let bg_nearest = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("zulvox-ui-image-bg-nearest"),
        layout: ctx.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(ctx.nearest_sampler),
            },
        ],
    });
    let cpu_bytes = rgba.len() as u64;
    let gpu_bytes = u64::from(w) * u64::from(h) * 4;
    ctx.residency
        .mark_resident(typed_key, cpu_bytes, gpu_bytes, ctx.frame);
    ctx.cache.insert(
        cache_id.clone(),
        UiImageTex {
            _tex: tex,
            bg_linear,
            bg_nearest,
            width: w,
            height: h,
        },
    );
    Some((cache_id, w, h))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn build_ui_geometry(
    doc: &UiDocument,
    logical_width: f32,
    logical_height: f32,
    ui_scale: f32,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    default_font_asset: Option<&str>,
    hovered_id: Option<&str>,
    pressed_id: Option<&str>,
    focused_id: Option<&str>,
    open_dropdown_id: Option<&str>,
    active_text_input_id: Option<&str>,
    transitions: Option<&mut HashMap<String, NodeTransitionState>>,
    render_dt_s: f32,
    font_ctx: Option<&mut UiFontRenderCtx<'_>>,
    img_ctx: Option<&mut UiImageCtx<'_>>,
) -> Vec<UiDrawBatch> {
    build_ui_geometry_with_options(
        doc,
        logical_width,
        logical_height,
        ui_scale,
        strings,
        bindings,
        default_font_asset,
        hovered_id,
        pressed_id,
        focused_id,
        open_dropdown_id,
        active_text_input_id,
        transitions,
        render_dt_s,
        font_ctx,
        img_ctx,
        &AccessibilitySettings::default(),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_ui_geometry_with_options(
    doc: &UiDocument,
    logical_width: f32,
    logical_height: f32,
    ui_scale: f32,
    strings: &BTreeMap<String, String>,
    bindings: &BTreeMap<String, String>,
    default_font_asset: Option<&str>,
    hovered_id: Option<&str>,
    pressed_id: Option<&str>,
    focused_id: Option<&str>,
    open_dropdown_id: Option<&str>,
    active_text_input_id: Option<&str>,
    transitions: Option<&mut HashMap<String, NodeTransitionState>>,
    render_dt_s: f32,
    mut font_ctx: Option<&mut UiFontRenderCtx<'_>>,
    mut img_ctx: Option<&mut UiImageCtx<'_>>,
    accessibility: &AccessibilitySettings,
    text_inputs: Option<&BTreeMap<String, TextEditState>>,
) -> Vec<UiDrawBatch> {
    let layout_opts = UiLayoutOptions {
        default_font_asset,
        font_metrics: font_ctx
            .as_deref()
            .map(|fc| fc.font_library as &dyn UiFontMetrics),
    };
    let Ok(layout) = layout_ui_with_options(
        doc,
        logical_width,
        logical_height,
        strings,
        bindings,
        &layout_opts,
    ) else {
        return Vec::new();
    };
    let aa_width = 0.75 / ui_scale.max(0.5);
    let dt_ms = (render_dt_s.clamp(0.0, 0.25)) * 1000.0;
    let hc = accessibility.high_contrast;
    let hc_bg = |alpha: f32| -> [f32; 4] { [0.0, 0.0, 0.0, alpha.clamp(0.88, 1.0)] };
    let hc_fg = |opacity: f32| -> [f32; 4] { [1.0, 1.0, 1.0, opacity.clamp(0.0, 1.0)] };
    let hc_accent = |opacity: f32| -> [f32; 4] { [1.0, 1.0, 0.0, opacity.clamp(0.0, 1.0)] };
    let hc_border = |opacity: f32| -> [f32; 4] { [1.0, 1.0, 1.0, opacity.clamp(0.0, 1.0)] };
    let focus_ring_color = |opacity: f32| -> [f32; 4] {
        if hc {
            [1.0, 1.0, 0.0, opacity.clamp(0.0, 1.0)]
        } else {
            [
                srgb_to_linear(0.22),
                srgb_to_linear(0.74),
                srgb_to_linear(0.97),
                opacity.clamp(0.0, 1.0),
            ]
        }
    };

    let mut paddings = Vec::with_capacity(layout.nodes.len());
    collect_paddings(&doc.root, &mut paddings);

    let mut draws: Vec<UiDrawBatch> = Vec::new();
    let mut deferred_dropdown: Option<&ComputedUiNode> = None;
    let mut trans_map = transitions;

    for (idx, node) in layout.nodes.iter().enumerate() {
        if !node.visible || node.width <= 0.0 || node.height <= 0.0 {
            continue;
        }
        let target_opacity = node.opacity;
        let target_bg = node.background.as_deref().and_then(parse_hex_rgba);
        let target_fg = node.color.as_deref().and_then(parse_hex_rgba);
        let (eff_opacity, eff_off_x, eff_off_y, eff_bg_opt, eff_fg_opt) =
            if let Some(ref mut tm) = trans_map {
                let st = tm
                    .entry(node.id.clone())
                    .or_insert_with(|| NodeTransitionState {
                        opacity: target_opacity,
                        offset_x: node.offset_x,
                        offset_y: node.offset_y,
                        bg_srgb: target_bg,
                        fg_srgb: target_fg,
                    });
                let ao = if accessibility.reduced_motion {
                    1.0
                } else {
                    transition_alpha(&node.transitions, "opacity", dt_ms)
                };
                st.opacity = lerp_f32(st.opacity, target_opacity, ao);
                let ax = if accessibility.reduced_motion {
                    1.0
                } else {
                    transition_alpha(&node.transitions, "offset-x", dt_ms)
                };
                st.offset_x = lerp_f32(st.offset_x, node.offset_x, ax);
                let ay = if accessibility.reduced_motion {
                    1.0
                } else {
                    transition_alpha(&node.transitions, "offset-y", dt_ms)
                };
                st.offset_y = lerp_f32(st.offset_y, node.offset_y, ay);
                if let Some(tbg) = target_bg {
                    let ab = if accessibility.reduced_motion {
                        1.0
                    } else {
                        transition_alpha(&node.transitions, "background", dt_ms)
                    };
                    st.bg_srgb = Some(match st.bg_srgb {
                        Some(cur) => lerp_rgba(cur, tbg, ab),
                        None => tbg,
                    });
                }
                if let Some(tfg) = target_fg {
                    let ac = if accessibility.reduced_motion {
                        1.0
                    } else {
                        transition_alpha(&node.transitions, "color", dt_ms)
                    };
                    st.fg_srgb = Some(match st.fg_srgb {
                        Some(cur) => lerp_rgba(cur, tfg, ac),
                        None => tfg,
                    });
                }
                (st.opacity, st.offset_x, st.offset_y, st.bg_srgb, st.fg_srgb)
            } else {
                (target_opacity, 0.0, 0.0, target_bg, target_fg)
            };
        if eff_opacity <= 0.001 {
            continue;
        }
        let mut node_local = node.clone();
        node_local.opacity = eff_opacity;
        if trans_map.is_some() {
            node_local.x += eff_off_x - node.offset_x;
            node_local.y += eff_off_y - node.offset_y;
        }
        let node = &node_local;

        // Clip check for descendants of ScrollView.
        if let Some(c) = node.clip_rect
            && (node.x + node.width <= c[0]
                || node.x >= c[0] + c[2]
                || node.y + node.height <= c[1]
                || node.y >= c[1] + c[3])
        {
            continue;
        }

        let padding = paddings.get(idx).copied().unwrap_or([0.0; 4]);
        let is_interactive = matches!(
            node.kind,
            UiNodeKind::Button
                | UiNodeKind::Slider
                | UiNodeKind::Toggle
                | UiNodeKind::Dropdown
                | UiNodeKind::TextInput
        ) || node.action.is_some();
        let is_hovered = is_interactive && hovered_id == Some(node.id.as_str());
        let is_pressed = is_interactive && pressed_id == Some(node.id.as_str());
        let is_focused = is_interactive && focused_id == Some(node.id.as_str());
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
                let mut bg_srgb = eff_bg_opt.unwrap_or(default_bg);
                if is_pressed {
                    bg_srgb = tint_srgb(bg_srgb, -0.14);
                } else if is_hovered {
                    bg_srgb = tint_srgb(bg_srgb, 0.14);
                }
                let mut bg = if hc {
                    hc_bg(node.opacity)
                } else {
                    [
                        srgb_to_linear(bg_srgb[0]),
                        srgb_to_linear(bg_srgb[1]),
                        srgb_to_linear(bg_srgb[2]),
                        (bg_srgb[3] * node.opacity).clamp(0.0, 1.0),
                    ]
                };
                if hc && node.kind == UiNodeKind::Button && is_hovered {
                    bg = [0.06, 0.06, 0.06, 1.0];
                }

                let border_fallback = if is_focused && accessibility.focus_ring_visible {
                    focus_ring_color(node.opacity)
                } else if is_hovered && node.kind == UiNodeKind::Button {
                    [0.576, 0.773, 0.992, 1.0] // #93c5fd
                } else {
                    [0.278, 0.333, 0.412, 1.0] // #475569
                };
                let eff_bw = if hc || (is_focused && accessibility.focus_ring_visible) {
                    bw.max(2.0)
                } else if bw > 0.0 {
                    bw
                } else if is_hovered && node.kind == UiNodeKind::Button {
                    2.0
                } else {
                    0.0
                };
                let border = if hc {
                    if is_focused && accessibility.focus_ring_visible {
                        hc_accent(node.opacity)
                    } else {
                        hc_border(node.opacity)
                    }
                } else if eff_bw > 0.0 {
                    let b_hex = if (is_focused && accessibility.focus_ring_visible)
                        || (is_hovered && node.kind == UiNodeKind::Button)
                    {
                        None
                    } else {
                        node.border_color.as_deref()
                    };
                    parse_ui_color_linear(b_hex, border_fallback, node.opacity)
                } else {
                    [0.0; 4]
                };

                let pixelated = node.image_rendering == Some(UiImageRendering::Pixelated);
                let drawn_image = if let Some(ref img_ref) = node.image_asset
                    && let Some(ref mut ic) = img_ctx
                    && let Some((key, iw, ih)) = ensure_ui_image(ic, img_ref)
                {
                    let tint = [1.0, 1.0, 1.0, node.opacity.clamp(0.0, 1.0)];
                    let bind = UiBindTarget::Image { key, pixelated };
                    let mut iv = Vec::new();
                    let mut ii = Vec::new();
                    if let Some(slice) = node.slice {
                        push_nine_slice_quads(
                            &mut iv,
                            &mut ii,
                            node.x,
                            node.y,
                            node.width,
                            node.height,
                            iw as f32,
                            ih as f32,
                            slice,
                            tint,
                            2.0,
                            aa_width,
                        );
                    } else {
                        push_quad(
                            &mut iv,
                            &mut ii,
                            QuadSpec {
                                x: node.x,
                                y: node.y,
                                w: node.width,
                                h: node.height,
                                uv0: [0.0, 0.0],
                                uv1: [1.0, 1.0],
                                color: tint,
                                border_color: [0.0; 4],
                                border_width: 0.0,
                                border_radius: 0.0,
                                mode: 2.0,
                                aa_width,
                            },
                        );
                    }
                    if !ii.is_empty() {
                        if let Some(last) = draws.last_mut()
                            && last.bind == bind
                        {
                            let base = last.verts.len() as u32;
                            last.verts.extend(iv);
                            last.indices.extend(ii.into_iter().map(|i| i + base));
                        } else {
                            draws.push(UiDrawBatch {
                                bind,
                                verts: iv,
                                indices: ii,
                            });
                        }
                    }
                    true
                } else {
                    false
                };

                if !drawn_image {
                    push_flat_quad(
                        &mut draws,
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
                            mode: 0.0,
                            aa_width,
                        },
                    );
                    if node.kind == UiNodeKind::Panel
                        && let Some(slice) = node.slice
                    {
                        let st = slice[0].max(2.0).min(node.height * 0.25);
                        let sr = slice[1].max(2.0).min(node.width * 0.25);
                        let sb = slice[2].max(2.0).min(node.height * 0.25);
                        let sl = slice[3].max(2.0).min(node.width * 0.25);
                        let inner_x = node.x + sl * 0.5;
                        let inner_y = node.y + st * 0.5;
                        let inner_w = (node.width - (sl + sr) * 0.5).max(0.0);
                        let inner_h = (node.height - (st + sb) * 0.5).max(0.0);
                        if inner_w > 2.0 && inner_h > 2.0 {
                            let bevel = if eff_bw > 0.0 {
                                [
                                    border[0],
                                    border[1],
                                    border[2],
                                    (border[3] * 0.35).clamp(0.0, 1.0),
                                ]
                            } else {
                                [0.58, 0.72, 0.90, 0.22 * node.opacity]
                            };
                            push_flat_quad(
                                &mut draws,
                                QuadSpec {
                                    x: inner_x,
                                    y: inner_y,
                                    w: inner_w,
                                    h: inner_h,
                                    uv0: [0.0, 0.0],
                                    uv1: [1.0, 1.0],
                                    color: [0.0; 4],
                                    border_color: bevel,
                                    border_width: 1.0,
                                    border_radius: (br - 2.0).max(0.0),
                                    mode: 0.0,
                                    aa_width,
                                },
                            );
                        }
                    }
                }

                if let Some(ref text) = node.text {
                    let fg = if hc {
                        hc_fg(node.opacity)
                    } else {
                        parse_ui_color_linear(
                            node.color.as_deref(),
                            [0.973, 0.980, 0.988, 1.0], // #f8fafc
                            node.opacity,
                        )
                    };
                    let centered = matches!(node.kind, UiNodeKind::Button | UiNodeKind::Badge);
                    push_text_unified(
                        &mut draws,
                        text,
                        node,
                        padding,
                        fg,
                        centered,
                        font_ctx.as_deref_mut(),
                    );
                }
                if is_focused && accessibility.focus_ring_visible {
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: node.x - 3.0,
                            y: node.y - 3.0,
                            w: node.width + 6.0,
                            h: node.height + 6.0,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: [0.0; 4],
                            border_color: focus_ring_color(node.opacity),
                            border_width: 2.5,
                            border_radius: br + 3.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
            }
            UiNodeKind::ProgressBar => {
                let track_bg = if hc {
                    hc_bg(node.opacity)
                } else {
                    parse_ui_color_linear(
                        node.background.as_deref(),
                        [0.118, 0.161, 0.231, 0.95], // #1e293b
                        node.opacity,
                    )
                };
                let border = if hc {
                    hc_border(node.opacity)
                } else if bw > 0.0 {
                    parse_ui_color_linear(
                        node.border_color.as_deref(),
                        [0.278, 0.333, 0.412, 1.0],
                        node.opacity,
                    )
                } else {
                    [0.0; 4]
                };
                push_flat_quad(
                    &mut draws,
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
                        mode: 0.0,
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
                let fill_x = node.x + bw;
                let fill_y = node.y + bw;
                let inner_w = (node.width - 2.0 * bw).max(0.0);
                let inner_h = (node.height - 2.0 * bw).max(0.0);
                let fill_r = (br - bw).max(0.0);
                let orientation = node
                    .orientation
                    .unwrap_or(UiProgressOrientation::Horizontal);
                if let Some(n) = node.segments.filter(|&n| n >= 1) {
                    let gap = node.segment_gap_px.unwrap_or(2.0).max(0.0);
                    let filled_count = (ratio * n as f32).floor().clamp(0.0, n as f32) as u32;
                    let seg_col = parse_ui_color_linear(
                        node.segment_color.as_deref().or(node.color.as_deref()),
                        [0.133, 0.773, 0.369, 1.0], // #22c55e
                        node.opacity,
                    );
                    let total_gap = gap * (n.saturating_sub(1)) as f32;
                    match orientation {
                        UiProgressOrientation::Horizontal => {
                            let slot_w = ((inner_w - total_gap).max(0.0)) / n as f32;
                            for i in 0..filled_count {
                                let sx = fill_x + i as f32 * (slot_w + gap);
                                push_flat_quad(
                                    &mut draws,
                                    QuadSpec {
                                        x: sx,
                                        y: fill_y,
                                        w: slot_w,
                                        h: inner_h,
                                        uv0: [0.0, 0.0],
                                        uv1: [1.0, 1.0],
                                        color: seg_col,
                                        border_color: [0.0; 4],
                                        border_width: 0.0,
                                        border_radius: fill_r,
                                        mode: 0.0,
                                        aa_width,
                                    },
                                );
                            }
                        }
                        UiProgressOrientation::Vertical => {
                            let slot_h = ((inner_h - total_gap).max(0.0)) / n as f32;
                            for i in 0..filled_count {
                                let sy =
                                    fill_y + inner_h - (i + 1) as f32 * slot_h - i as f32 * gap;
                                push_flat_quad(
                                    &mut draws,
                                    QuadSpec {
                                        x: fill_x,
                                        y: sy,
                                        w: inner_w,
                                        h: slot_h,
                                        uv0: [0.0, 0.0],
                                        uv1: [1.0, 1.0],
                                        color: seg_col,
                                        border_color: [0.0; 4],
                                        border_width: 0.0,
                                        border_radius: fill_r,
                                        mode: 0.0,
                                        aa_width,
                                    },
                                );
                            }
                        }
                    }
                } else if ratio > 0.001 {
                    let fill_col = parse_ui_color_linear(
                        node.color.as_deref(),
                        [0.133, 0.773, 0.369, 1.0], // #22c55e
                        node.opacity,
                    );
                    let (fx, fy, fw, fh) = match orientation {
                        UiProgressOrientation::Horizontal => {
                            (fill_x, fill_y, inner_w * ratio, inner_h)
                        }
                        UiProgressOrientation::Vertical => {
                            let fh = inner_h * ratio;
                            (fill_x, fill_y + inner_h - fh, inner_w, fh)
                        }
                    };
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: fx,
                            y: fy,
                            w: fw,
                            h: fh,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: fill_col,
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: fill_r,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
            }
            UiNodeKind::Text => {
                if hc || node.background.is_some() || (bw > 0.0 && node.border_color.is_some()) {
                    let bg = if hc {
                        if node.background.is_some() {
                            hc_bg(node.opacity)
                        } else {
                            [0.0; 4]
                        }
                    } else {
                        parse_ui_color_linear(
                            node.background.as_deref(),
                            [0.0, 0.0, 0.0, 0.0],
                            node.opacity,
                        )
                    };
                    let border = if hc && bw > 0.0 {
                        hc_border(node.opacity)
                    } else {
                        parse_ui_color_linear(
                            node.border_color.as_deref(),
                            [0.278, 0.333, 0.412, 1.0],
                            node.opacity,
                        )
                    };
                    if bg[3] > 0.0 || (bw > 0.0 && border[3] > 0.0) {
                        push_flat_quad(
                            &mut draws,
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
                                mode: 0.0,
                                aa_width,
                            },
                        );
                    }
                }
                if let Some(ref text) = node.text {
                    let fg = if hc {
                        hc_fg(node.opacity)
                    } else {
                        parse_ui_color_linear(
                            node.color.as_deref(),
                            [0.973, 0.980, 0.988, 1.0],
                            node.opacity,
                        )
                    };
                    push_text_unified(
                        &mut draws,
                        text,
                        node,
                        padding,
                        fg,
                        false,
                        font_ctx.as_deref_mut(),
                    );
                }
            }
            UiNodeKind::Slider => {
                let mn = node.min.unwrap_or(0.0);
                let mx = node.max.unwrap_or(1.0);
                let val = node.value.unwrap_or(mn);
                let ratio = if mx > mn && val.is_finite() {
                    ((val - mn) / (mx - mn)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let track_h = 6.0_f32.min(node.height * 0.4);
                let track_y = node.y + (node.height - track_h) * 0.5;
                let track_bg = if hc {
                    hc_bg(node.opacity)
                } else {
                    parse_ui_color_linear(
                        node.background.as_deref(),
                        [0.118, 0.161, 0.231, 0.95],
                        node.opacity,
                    )
                };
                if is_focused && accessibility.focus_ring_visible {
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: node.x - 3.0,
                            y: node.y - 3.0,
                            w: node.width + 6.0,
                            h: node.height + 6.0,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: [0.0; 4],
                            border_color: focus_ring_color(node.opacity),
                            border_width: 2.5,
                            border_radius: 6.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
                push_flat_quad(
                    &mut draws,
                    QuadSpec {
                        x: node.x,
                        y: track_y,
                        w: node.width,
                        h: track_h,
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: track_bg,
                        border_color: [0.278, 0.333, 0.412, node.opacity],
                        border_width: 1.0,
                        border_radius: track_h * 0.5,
                        mode: 0.0,
                        aa_width,
                    },
                );
                let fill_col = parse_ui_color_linear(
                    node.color.as_deref(),
                    [0.22, 0.74, 0.97, 1.0],
                    node.opacity,
                );
                let fill_w = (node.width * ratio).max(0.0);
                if fill_w > 0.5 {
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: node.x,
                            y: track_y,
                            w: fill_w,
                            h: track_h,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: fill_col,
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: track_h * 0.5,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
                let knob_s = 14.0_f32.min(node.height);
                let knob_x = (node.x + fill_w - knob_s * 0.5)
                    .clamp(node.x, (node.x + node.width - knob_s).max(node.x));
                let knob_y = node.y + (node.height - knob_s) * 0.5;
                push_flat_quad(
                    &mut draws,
                    QuadSpec {
                        x: knob_x,
                        y: knob_y,
                        w: knob_s,
                        h: knob_s,
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: [0.95, 0.97, 0.99, node.opacity],
                        border_color: if is_focused || is_hovered {
                            [
                                srgb_to_linear(0.22),
                                srgb_to_linear(0.74),
                                srgb_to_linear(0.97),
                                node.opacity,
                            ]
                        } else {
                            [0.15, 0.20, 0.28, node.opacity]
                        },
                        border_width: 1.5,
                        border_radius: knob_s * 0.5,
                        mode: 0.0,
                        aa_width,
                    },
                );
            }
            UiNodeKind::Toggle => {
                let checked = node.checked.unwrap_or(false);
                let pill_w = 36.0_f32.min(node.width);
                let pill_h = 20.0_f32.min(node.height);
                let pill_y = node.y + (node.height - pill_h) * 0.5;
                let bg_srgb = if checked {
                    [0.008, 0.518, 0.780, 1.0] // #0284c7
                } else {
                    [0.200, 0.255, 0.333, 1.0] // #334155
                };
                let bg = if hc {
                    hc_bg(node.opacity)
                } else {
                    [
                        srgb_to_linear(bg_srgb[0]),
                        srgb_to_linear(bg_srgb[1]),
                        srgb_to_linear(bg_srgb[2]),
                        node.opacity,
                    ]
                };
                let border = if hc {
                    if is_focused && accessibility.focus_ring_visible {
                        hc_accent(node.opacity)
                    } else {
                        hc_border(node.opacity)
                    }
                } else if is_focused && accessibility.focus_ring_visible {
                    focus_ring_color(node.opacity)
                } else if is_hovered {
                    [
                        srgb_to_linear(0.58),
                        srgb_to_linear(0.77),
                        srgb_to_linear(0.99),
                        node.opacity,
                    ]
                } else {
                    [0.278, 0.333, 0.412, node.opacity]
                };
                push_flat_quad(
                    &mut draws,
                    QuadSpec {
                        x: node.x,
                        y: pill_y,
                        w: pill_w,
                        h: pill_h,
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: bg,
                        border_color: border,
                        border_width: if (is_focused && accessibility.focus_ring_visible) || hc {
                            2.0
                        } else {
                            1.0
                        },
                        border_radius: pill_h * 0.5,
                        mode: 0.0,
                        aa_width,
                    },
                );
                if is_focused && accessibility.focus_ring_visible {
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: node.x - 3.0,
                            y: node.y - 3.0,
                            w: node.width + 6.0,
                            h: node.height + 6.0,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: [0.0; 4],
                            border_color: focus_ring_color(node.opacity),
                            border_width: 2.5,
                            border_radius: 6.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
                let knob_s = (pill_h - 4.0).max(6.0);
                let knob_x = if checked {
                    node.x + pill_w - knob_s - 2.0
                } else {
                    node.x + 2.0
                };
                push_flat_quad(
                    &mut draws,
                    QuadSpec {
                        x: knob_x,
                        y: pill_y + 2.0,
                        w: knob_s,
                        h: knob_s,
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: [0.95, 0.97, 0.99, node.opacity],
                        border_color: [0.0; 4],
                        border_width: 0.0,
                        border_radius: knob_s * 0.5,
                        mode: 0.0,
                        aa_width,
                    },
                );
                if let Some(ref text) = node.text {
                    let fg = if hc {
                        hc_fg(node.opacity)
                    } else {
                        parse_ui_color_linear(
                            eff_fg_opt.and(node.color.as_deref()),
                            [0.95, 0.96, 0.98, 1.0],
                            node.opacity,
                        )
                    };
                    let mut lbl_node = node.clone();
                    lbl_node.x = node.x + pill_w + 8.0;
                    lbl_node.width = (node.width - pill_w - 8.0).max(0.0);
                    push_text_unified(
                        &mut draws,
                        text,
                        &lbl_node,
                        [0.0; 4],
                        fg,
                        false,
                        font_ctx.as_deref_mut(),
                    );
                }
            }
            UiNodeKind::Dropdown => {
                let bg = if hc {
                    hc_bg(node.opacity)
                } else {
                    parse_ui_color_linear(
                        node.background.as_deref(),
                        [0.094, 0.133, 0.204, 0.96],
                        node.opacity,
                    )
                };
                let border = if hc {
                    if is_focused && accessibility.focus_ring_visible {
                        hc_accent(node.opacity)
                    } else {
                        hc_border(node.opacity)
                    }
                } else if (is_focused && accessibility.focus_ring_visible)
                    || open_dropdown_id == Some(node.id.as_str())
                {
                    focus_ring_color(node.opacity)
                } else {
                    parse_ui_color_linear(
                        node.border_color.as_deref(),
                        [0.278, 0.333, 0.412, 1.0],
                        node.opacity,
                    )
                };
                push_flat_quad(
                    &mut draws,
                    QuadSpec {
                        x: node.x,
                        y: node.y,
                        w: node.width,
                        h: node.height,
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: bg,
                        border_color: border,
                        border_width: if (is_focused && accessibility.focus_ring_visible) || hc {
                            2.0
                        } else {
                            bw.max(1.0)
                        },
                        border_radius: br.max(4.0),
                        mode: 0.0,
                        aa_width,
                    },
                );
                if is_focused && accessibility.focus_ring_visible {
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: node.x - 3.0,
                            y: node.y - 3.0,
                            w: node.width + 6.0,
                            h: node.height + 6.0,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: [0.0; 4],
                            border_color: focus_ring_color(node.opacity),
                            border_width: 2.5,
                            border_radius: br.max(4.0) + 3.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
                let cur_label = node
                    .selected_index
                    .and_then(|i| node.options.get(i))
                    .or_else(|| node.options.first())
                    .map(String::as_str)
                    .or(node.text.as_deref())
                    .unwrap_or("...");
                let fg = if hc {
                    hc_fg(node.opacity)
                } else {
                    parse_ui_color_linear(
                        node.color.as_deref(),
                        [0.95, 0.96, 0.98, 1.0],
                        node.opacity,
                    )
                };
                push_text_unified(
                    &mut draws,
                    cur_label,
                    node,
                    [
                        padding[0],
                        (padding[1]).max(18.0),
                        padding[2],
                        (padding[3]).max(8.0),
                    ],
                    fg,
                    false,
                    font_ctx.as_deref_mut(),
                );
                let mut chev_node = node.clone();
                chev_node.x = node.x + (node.width - 16.0).max(0.0);
                chev_node.width = 14.0;
                push_text_unified(
                    &mut draws,
                    "v",
                    &chev_node,
                    [0.0; 4],
                    fg,
                    true,
                    font_ctx.as_deref_mut(),
                );
                if open_dropdown_id == Some(node.id.as_str()) {
                    deferred_dropdown = layout.nodes.iter().find(|n| n.id == node.id);
                }
            }
            UiNodeKind::TextInput => {
                let is_typing = active_text_input_id == Some(node.id.as_str());
                let bg = if hc {
                    hc_bg(node.opacity)
                } else {
                    parse_ui_color_linear(
                        node.background.as_deref(),
                        [0.059, 0.086, 0.145, 0.96],
                        node.opacity,
                    )
                };
                let border = if hc {
                    if is_typing || (is_focused && accessibility.focus_ring_visible) {
                        hc_accent(node.opacity)
                    } else {
                        hc_border(node.opacity)
                    }
                } else if is_typing || (is_focused && accessibility.focus_ring_visible) {
                    focus_ring_color(node.opacity)
                } else {
                    parse_ui_color_linear(
                        node.border_color.as_deref(),
                        [0.278, 0.333, 0.412, 1.0],
                        node.opacity,
                    )
                };
                push_flat_quad(
                    &mut draws,
                    QuadSpec {
                        x: node.x,
                        y: node.y,
                        w: node.width,
                        h: node.height,
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: bg,
                        border_color: border,
                        border_width: if is_typing
                            || (is_focused && accessibility.focus_ring_visible)
                            || hc
                        {
                            2.0
                        } else {
                            bw.max(1.0)
                        },
                        border_radius: br.max(4.0),
                        mode: 0.0,
                        aa_width,
                    },
                );
                if is_focused && accessibility.focus_ring_visible {
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: node.x - 3.0,
                            y: node.y - 3.0,
                            w: node.width + 6.0,
                            h: node.height + 6.0,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: [0.0; 4],
                            border_color: focus_ring_color(node.opacity),
                            border_width: 2.5,
                            border_radius: br.max(4.0) + 3.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }

                let raw_txt = node.text.as_deref().unwrap_or("");
                let edit_state = text_inputs.and_then(|m| m.get(&node.id));
                let (composed_txt, preedit_span, caret_byte) = if let Some(st) = edit_state {
                    st.composed_display()
                } else {
                    (raw_txt.to_string(), None, raw_txt.len())
                };
                let (shown_owned, fg) = if !composed_txt.is_empty() {
                    let fg_col = if hc {
                        hc_fg(node.opacity)
                    } else {
                        parse_ui_color_linear(
                            node.color.as_deref(),
                            [0.96, 0.97, 0.99, 1.0],
                            node.opacity,
                        )
                    };
                    (composed_txt.clone(), fg_col)
                } else {
                    (
                        node.placeholder.as_deref().unwrap_or("").to_string(),
                        if hc {
                            [0.85, 0.85, 0.85, node.opacity]
                        } else {
                            [0.32, 0.38, 0.46, node.opacity]
                        },
                    )
                };
                let pad_l = padding[3].max(8.0);
                let shaped_composed = shape_and_measure_text(&composed_txt, node.font_size);
                let line0 = shaped_composed.lines.first();
                let line_start_x = if let Some(l0) = line0 {
                    if l0.base_direction == TextDirection::Rtl {
                        let inner_w = (node.width - 2.0 * bw).max(0.0);
                        node.x + bw + (inner_w - 4.0 - l0.width_px).max(pad_l)
                    } else {
                        node.x + bw + pad_l
                    }
                } else {
                    node.x + bw + pad_l
                };

                if is_typing
                    && let Some(st) = edit_state
                    && let Some((sel_s, sel_e)) = st.selection_range()
                    && let Some(l0) = line0
                {
                    let sx0 = line_start_x + caret_x_in_shaped_line(l0, 0, sel_s);
                    let sx1 = line_start_x + caret_x_in_shaped_line(l0, 0, sel_e);
                    let (lx, rx) = if sx0 <= sx1 { (sx0, sx1) } else { (sx1, sx0) };
                    let sel_h = (node.font_size * 1.15).min(node.height - 6.0).max(8.0);
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: lx,
                            y: node.y + (node.height - sel_h) * 0.5,
                            w: (rx - lx).max(2.0),
                            h: sel_h,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: if hc {
                                [0.25, 0.25, 0.0, 0.85 * node.opacity]
                            } else {
                                [0.18, 0.45, 0.85, 0.45 * node.opacity]
                            },
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: 2.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }

                if !shown_owned.is_empty() {
                    push_text_unified(
                        &mut draws,
                        &shown_owned,
                        node,
                        [0.0, 4.0, 0.0, pad_l],
                        fg,
                        false,
                        font_ctx.as_deref_mut(),
                    );
                }

                if let Some((pre_s, pre_e)) = preedit_span
                    && pre_e > pre_s
                    && let Some(l0) = line0
                {
                    let px0 = line_start_x + caret_x_in_shaped_line(l0, 0, pre_s);
                    let px1 = line_start_x + caret_x_in_shaped_line(l0, 0, pre_e);
                    let (ux, uw) = if px0 <= px1 {
                        (px0, (px1 - px0).max(4.0))
                    } else {
                        (px1, (px0 - px1).max(4.0))
                    };
                    let uy = (node.y + node.height * 0.5 + node.font_size * 0.52)
                        .min(node.y + node.height - 3.0);
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: ux,
                            y: uy,
                            w: uw,
                            h: (node.font_size * 0.12).max(2.0),
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: focus_ring_color(node.opacity),
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: 0.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }

                if is_typing {
                    let caret_rel = line0
                        .map(|l0| caret_x_in_shaped_line(l0, 0, caret_byte))
                        .unwrap_or(0.0);
                    let cx = (line_start_x + caret_rel + 1.0).min(node.x + node.width - 4.0);
                    let ch = (node.font_size * 1.15).min(node.height - 6.0).max(8.0);
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: cx,
                            y: node.y + (node.height - ch) * 0.5,
                            w: 1.5,
                            h: ch,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: focus_ring_color(node.opacity),
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: 0.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
            }
            UiNodeKind::ScrollView => {
                let draw_bg = node.background.is_some();
                let draw_border = bw > 0.0 && node.border_color.is_some();
                if draw_bg || draw_border {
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
                    push_flat_quad(
                        &mut draws,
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
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
                if let Some(ch) = node.content_height
                    && ch > node.height + 1.0
                {
                    let sy = node.scroll_y.unwrap_or(0.0);
                    let bar_w = 4.0;
                    let thumb_h = (node.height * (node.height / ch)).clamp(16.0, node.height);
                    let max_s = (ch - node.height).max(1.0);
                    let thumb_y = node.y + (sy / max_s) * (node.height - thumb_h);
                    push_flat_quad(
                        &mut draws,
                        QuadSpec {
                            x: node.x + node.width - bar_w - 2.0,
                            y: thumb_y,
                            w: bar_w,
                            h: thumb_h,
                            uv0: [0.0, 0.0],
                            uv1: [1.0, 1.0],
                            color: [0.45, 0.52, 0.62, 0.65 * node.opacity],
                            border_color: [0.0; 4],
                            border_width: 0.0,
                            border_radius: 2.0,
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
            }
            UiNodeKind::Container | UiNodeKind::Spacer | UiNodeKind::Image => {
                let pixelated = node.image_rendering == Some(UiImageRendering::Pixelated);
                let drawn_image = if node.kind == UiNodeKind::Image
                    && let Some(ref img_ref) = node.image_asset
                    && let Some(ref mut ic) = img_ctx
                    && let Some((key, iw, ih)) = ensure_ui_image(ic, img_ref)
                {
                    let tint = [1.0, 1.0, 1.0, node.opacity.clamp(0.0, 1.0)];
                    let bind = UiBindTarget::Image { key, pixelated };
                    let mut iv = Vec::new();
                    let mut ii = Vec::new();
                    if let Some(slice) = node.slice {
                        push_nine_slice_quads(
                            &mut iv,
                            &mut ii,
                            node.x,
                            node.y,
                            node.width,
                            node.height,
                            iw as f32,
                            ih as f32,
                            slice,
                            tint,
                            2.0,
                            aa_width,
                        );
                    } else {
                        push_quad(
                            &mut iv,
                            &mut ii,
                            QuadSpec {
                                x: node.x,
                                y: node.y,
                                w: node.width,
                                h: node.height,
                                uv0: [0.0, 0.0],
                                uv1: [1.0, 1.0],
                                color: tint,
                                border_color: [0.0; 4],
                                border_width: 0.0,
                                border_radius: 0.0,
                                mode: 2.0,
                                aa_width,
                            },
                        );
                    }
                    if !ii.is_empty() {
                        if let Some(last) = draws.last_mut()
                            && last.bind == bind
                        {
                            let base = last.verts.len() as u32;
                            last.verts.extend(iv);
                            last.indices.extend(ii.into_iter().map(|i| i + base));
                        } else {
                            draws.push(UiDrawBatch {
                                bind,
                                verts: iv,
                                indices: ii,
                            });
                        }
                    }
                    true
                } else {
                    false
                };
                let draw_bg = !drawn_image && node.background.is_some();
                let draw_border = !drawn_image && bw > 0.0 && node.border_color.is_some();
                if draw_bg || draw_border {
                    let bg = if hc && draw_bg {
                        hc_bg(node.opacity)
                    } else {
                        parse_ui_color_linear(
                            node.background.as_deref(),
                            [0.0, 0.0, 0.0, 0.0],
                            node.opacity,
                        )
                    };
                    let border = if draw_border {
                        if hc {
                            hc_border(node.opacity)
                        } else {
                            parse_ui_color_linear(
                                node.border_color.as_deref(),
                                [0.278, 0.333, 0.412, 1.0],
                                node.opacity,
                            )
                        }
                    } else {
                        [0.0; 4]
                    };
                    push_flat_quad(
                        &mut draws,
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
                            mode: 0.0,
                            aa_width,
                        },
                    );
                }
            }
        }
    }

    if let Some(dd) = deferred_dropdown {
        let row_h = (dd.font_size * 1.75).max(26.0);
        let popup_h = row_h * dd.options.len() as f32;
        let popup_y = if dd.y + dd.height + popup_h <= logical_height {
            dd.y + dd.height + 2.0
        } else {
            (dd.y - popup_h - 2.0).max(0.0)
        };
        push_flat_quad(
            &mut draws,
            QuadSpec {
                x: dd.x,
                y: popup_y,
                w: dd.width,
                h: popup_h,
                uv0: [0.0, 0.0],
                uv1: [1.0, 1.0],
                color: if hc {
                    hc_bg(1.0)
                } else {
                    [
                        srgb_to_linear(0.06),
                        srgb_to_linear(0.09),
                        srgb_to_linear(0.16),
                        0.98,
                    ]
                },
                border_color: if hc {
                    hc_accent(1.0)
                } else {
                    [
                        srgb_to_linear(0.22),
                        srgb_to_linear(0.74),
                        srgb_to_linear(0.97),
                        1.0,
                    ]
                },
                border_width: if hc { 2.0 } else { 1.5 },
                border_radius: 4.0,
                mode: 0.0,
                aa_width,
            },
        );
        for (oi, opt) in dd.options.iter().enumerate() {
            let oy = popup_y + oi as f32 * row_h;
            let sel = dd.selected_index == Some(oi);
            if sel {
                push_flat_quad(
                    &mut draws,
                    QuadSpec {
                        x: dd.x + 2.0,
                        y: oy + 2.0,
                        w: (dd.width - 4.0).max(0.0),
                        h: (row_h - 4.0).max(0.0),
                        uv0: [0.0, 0.0],
                        uv1: [1.0, 1.0],
                        color: [
                            srgb_to_linear(0.10),
                            srgb_to_linear(0.25),
                            srgb_to_linear(0.45),
                            0.95,
                        ],
                        border_color: [0.0; 4],
                        border_width: 0.0,
                        border_radius: 3.0,
                        mode: 0.0,
                        aa_width,
                    },
                );
            }
            let mut onode = dd.clone();
            onode.y = oy;
            onode.height = row_h;
            push_text_unified(
                &mut draws,
                opt,
                &onode,
                [0.0, 6.0, 0.0, 8.0],
                [0.95, 0.97, 0.99, 1.0],
                false,
                font_ctx.as_deref_mut(),
            );
        }
    }

    let _ = clip_quad_to_rect;
    draws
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
    font_bgl: wgpu::BindGroupLayout,
    font_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    glyph_atlas: DynamicGlyphAtlas,
    font_library: UiFontLibrary,
    custom_ttf_atlases: HashMap<(String, bool), DynamicGlyphAtlas>,
    bitmap_font_gpu: HashMap<(String, bool), BitmapFontGpu>,
    default_font_asset: Option<String>,
    project_root: Option<std::path::PathBuf>,
    project_generation: u64,
    frame_counter: u64,
    image_cache: HashMap<String, UiImageTex>,
    image_residency: AssetResidencyTracker,
    font_residency: AssetResidencyTracker,
    bitmap_font_deps: HashMap<String, String>,
    known_assets: BTreeMap<String, AssetDecl>,
    layers: Vec<UiLayerBuffers>,
    slot_batches: Vec<Vec<UiLayerBuffers>>,
    pub focused_id: Option<String>,
    pub open_dropdown_id: Option<String>,
    pub active_text_input_id: Option<String>,
    pub render_dt_s: f32,
    pub accessibility: AccessibilitySettings,
    pub disable_os_fonts: bool,
    pub text_inputs: BTreeMap<String, TextEditState>,
    transitions: HashMap<String, NodeTransitionState>,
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

        let font_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-ui-font-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..wgpu::SamplerDescriptor::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-ui-nearest-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..wgpu::SamplerDescriptor::default()
        });
        let glyph_atlas = DynamicGlyphAtlas::new(device, queue, &font_bgl, &font_sampler);
        let layers = vec![UiLayerBuffers::new(device, &uniform_bgl, "0")];

        Self {
            shader,
            layout,
            uniform_bgl,
            font_bgl,
            font_sampler,
            nearest_sampler,
            pipelines: HashMap::new(),
            glyph_atlas,
            font_library: UiFontLibrary::new(None),
            custom_ttf_atlases: HashMap::new(),
            bitmap_font_gpu: HashMap::new(),
            default_font_asset: None,
            project_root: None,
            project_generation: 0,
            frame_counter: 0,
            image_cache: HashMap::new(),
            image_residency: AssetResidencyTracker::new(),
            font_residency: AssetResidencyTracker::new(),
            bitmap_font_deps: HashMap::new(),
            known_assets: BTreeMap::new(),
            layers,
            slot_batches: vec![Vec::new()],
            focused_id: None,
            open_dropdown_id: None,
            active_text_input_id: None,
            render_dt_s: 1.0 / 60.0,
            accessibility: AccessibilitySettings::default(),
            disable_os_fonts: false,
            text_inputs: BTreeMap::new(),
            transitions: HashMap::new(),
        }
    }

    /// Applies [`AccessibilitySettings`] (`ui_scale_override`, `high_contrast`, `reduced_motion`,
    /// `focus_ring_visible`) for subsequent UI render passes.
    pub fn set_accessibility(&mut self, settings: AccessibilitySettings) {
        self.accessibility = settings.normalized();
    }

    /// Enables or disables optional OS font fallback (`C:\Windows\Fonts`, etc.), forcing strictly
    /// bundled + pure-Rust fallback glyphs when `true` for clean-machine parity testing.
    pub fn set_disable_os_fonts(&mut self, disable: bool) {
        self.disable_os_fonts = disable;
        self.glyph_atlas.set_disable_os_fonts(disable);
        for atlas in self.custom_ttf_atlases.values_mut() {
            atlas.set_disable_os_fonts(disable);
        }
    }

    /// Sets or clears the grapheme-aware [`TextEditState`] (including IME preedit composition and
    /// selection) for a `TextInput` node ID.
    pub fn set_text_edit_state(
        &mut self,
        node_id: impl Into<String>,
        state: Option<TextEditState>,
    ) {
        let id = node_id.into();
        match state {
            Some(st) => {
                self.text_inputs.insert(id, st);
            }
            None => {
                self.text_inputs.remove(&id);
            }
        }
    }

    /// Sets the project root directory used for resolving `imageAsset` and custom font UI assets.
    pub fn set_project_root(&mut self, root: Option<std::path::PathBuf>) {
        let next_gen = self.project_generation.wrapping_add(1);
        self.set_project_root_with_generation(root, next_gen);
    }

    /// Sets the project root directory and generation, clearing all project-scoped UI image and
    /// font caches.
    pub fn set_project_root_with_generation(
        &mut self,
        root: Option<std::path::PathBuf>,
        project_generation: u64,
    ) {
        self.project_generation = project_generation;
        self.font_library
            .set_project_root_with_generation(root.clone(), project_generation);
        self.project_root = root;
        self.image_cache.clear();
        self.custom_ttf_atlases.clear();
        self.bitmap_font_gpu.clear();
        self.bitmap_font_deps.clear();
        self.known_assets.clear();
        self.image_residency.clear_all_entries();
        self.font_residency.clear_all_entries();
    }

    pub fn project_generation(&self) -> u64 {
        self.project_generation
    }

    pub fn cache_stats(&self) -> AssetCacheStats {
        let mut stats = self
            .image_residency
            .stats()
            .combine(self.font_residency.stats());
        stats.failed_count += self.font_library.failed_count();
        stats
    }

    /// Invalidates UI images, custom TTF fonts, and bitmap fonts matching `rel_path_or_key` or
    /// depending on a texture at `rel_path_or_key`.
    pub fn invalidate_asset(&mut self, rel_path_or_key: &str) {
        let mut targets = BTreeSet::new();
        let norm = normalize_asset_source(rel_path_or_key);
        if !norm.is_empty() {
            targets.insert(norm);
        }
        if let Some(decl) = self.known_assets.get(rel_path_or_key) {
            targets.insert(normalize_asset_source(&decl.path));
        }
        for src in self.font_library.invalidate_asset(rel_path_or_key) {
            targets.insert(src);
        }
        for t in &targets {
            self.image_residency.bump_dependency_revision(t);
            self.font_residency.bump_dependency_revision(t);
        }
        let dependent_bitmap_ids: Vec<String> = self
            .bitmap_font_deps
            .iter()
            .filter(|(_, tex_src)| targets.contains(*tex_src))
            .map(|(cache_id, _)| cache_id.clone())
            .collect();
        self.image_cache
            .retain(|cache_id, _| !targets.iter().any(|t| cache_id_matches_source(cache_id, t)));
        self.custom_ttf_atlases.retain(|(cache_id, _), _| {
            !targets.iter().any(|t| cache_id_matches_source(cache_id, t))
        });
        self.bitmap_font_gpu.retain(|(cache_id, _), _| {
            !dependent_bitmap_ids.contains(cache_id)
                && !targets.iter().any(|t| cache_id_matches_source(cache_id, t))
        });
        self.bitmap_font_deps.retain(|cache_id, tex_src| {
            !dependent_bitmap_ids.contains(cache_id) && !targets.contains(tex_src)
        });
        self.image_residency
            .invalidate_matching(|k| targets.contains(&k.resolved_source));
        self.font_residency
            .invalidate_matching(|k| targets.contains(&k.resolved_source));
    }

    /// Returns the number of allocated dynamic Unicode font atlas pages.
    pub fn glyph_page_count(&self) -> usize {
        self.glyph_atlas.pages.len()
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
        self.encode_document_slot_scaled_with_assets(
            device, queue, encoder, color_view, format, width, height, ui_scale, doc, strings,
            bindings, hovered_id, pressed_id, slot, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_document_slot_scaled_with_assets(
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
        assets: Option<&BTreeMap<String, zulvox_contract::AssetDecl>>,
    ) -> bool {
        let requested_scale = self
            .accessibility
            .ui_scale_override
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(ui_scale);
        let eff_scale = if requested_scale.is_finite() && requested_scale > 0.0 {
            requested_scale.clamp(0.5, 4.0)
        } else {
            1.0
        };
        let logical_w = (width as f32 / eff_scale).max(1.0);
        let logical_h = (height as f32 / eff_scale).max(1.0);
        if let Some(a) = assets {
            self.font_library.sync_assets(a);
            for (k, v) in a {
                self.known_assets.insert(k.clone(), v.clone());
            }
        }
        self.frame_counter = self.frame_counter.wrapping_add(1);
        let default_font_opt = if slot == 0 {
            self.default_font_asset.clone()
        } else {
            None
        };
        let mut img_ctx = UiImageCtx {
            project_root: self.project_root.as_deref(),
            project_generation: self.project_generation,
            frame: self.frame_counter,
            assets,
            cache: &mut self.image_cache,
            residency: &mut self.image_residency,
            device,
            queue,
            bgl: &self.font_bgl,
            linear_sampler: &self.font_sampler,
            nearest_sampler: &self.nearest_sampler,
        };
        let mut font_ctx = UiFontRenderCtx {
            font_library: &self.font_library,
            default_atlas: &mut self.glyph_atlas,
            custom_ttf: &mut self.custom_ttf_atlases,
            bitmap_gpu: &mut self.bitmap_font_gpu,
            residency: &mut self.font_residency,
            bitmap_font_deps: &mut self.bitmap_font_deps,
            frame: self.frame_counter,
            device,
            queue,
            bgl: &self.font_bgl,
            linear_sampler: &self.font_sampler,
            nearest_sampler: &self.nearest_sampler,
        };
        let draws = build_ui_geometry_with_options(
            doc,
            logical_w,
            logical_h,
            eff_scale,
            strings,
            bindings,
            default_font_opt.as_deref(),
            hovered_id,
            pressed_id,
            self.focused_id.as_deref(),
            self.open_dropdown_id.as_deref(),
            self.active_text_input_id.as_deref(),
            Some(&mut self.transitions),
            self.render_dt_s,
            Some(&mut font_ctx),
            Some(&mut img_ctx),
            &self.accessibility,
            Some(&self.text_inputs),
        );
        self.glyph_atlas.flush_dirty(queue);
        for atlas in self.custom_ttf_atlases.values_mut() {
            atlas.flush_dirty(queue);
        }
        if draws.is_empty() {
            return false;
        }
        self.ensure_pipeline(device, format);
        while self.layers.len() <= slot {
            let suffix = self.layers.len().to_string();
            self.layers
                .push(UiLayerBuffers::new(device, &self.uniform_bgl, &suffix));
        }
        while self.slot_batches.len() <= slot {
            self.slot_batches.push(Vec::new());
        }
        let uni = UiUniforms {
            viewport: [logical_w, logical_h, eff_scale, 0.0],
        };
        queue.write_buffer(&self.layers[slot].uniform_buf, 0, bytemuck::bytes_of(&uni));
        let batch_bufs = &mut self.slot_batches[slot];
        while batch_bufs.len() < draws.len() {
            let suffix = format!("s{slot}-b{}", batch_bufs.len());
            batch_bufs.push(UiLayerBuffers::new(device, &self.uniform_bgl, &suffix));
        }
        for (bi, batch) in draws.iter().enumerate() {
            let bl = &mut batch_bufs[bi];
            bl.ensure_capacity(device, batch.verts.len(), batch.indices.len());
            queue.write_buffer(&bl.vb, 0, bytemuck::cast_slice(&batch.verts));
            queue.write_buffer(&bl.ib, 0, bytemuck::cast_slice(&batch.indices));
        }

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
        pass.set_bind_group(0, &self.layers[slot].uniform_bg, &[]);
        for (bi, batch) in draws.iter().enumerate() {
            if batch.indices.is_empty() {
                continue;
            }
            let bg = match batch.bind {
                UiBindTarget::DefaultFont { page, .. } => {
                    self.glyph_atlas.pages.get(page).map(|pg| &pg.bg)
                }
                UiBindTarget::CustomTtf {
                    ref key,
                    anti_alias,
                    page,
                } => self
                    .custom_ttf_atlases
                    .get(&(key.clone(), anti_alias))
                    .and_then(|a| a.pages.get(page))
                    .map(|pg| &pg.bg),
                UiBindTarget::BitmapFont {
                    ref key,
                    anti_alias,
                } => self
                    .bitmap_font_gpu
                    .get(&(key.clone(), anti_alias))
                    .map(|bf| &bf.bg),
                UiBindTarget::Image { ref key, pixelated } => self.image_cache.get(key).map(|t| {
                    if pixelated {
                        &t.bg_nearest
                    } else {
                        &t.bg_linear
                    }
                }),
            };
            if let Some(bg) = bg {
                let bl = &self.slot_batches[slot][bi];
                pass.set_bind_group(1, bg, &[]);
                pass.set_vertex_buffer(0, bl.vb.slice(..));
                pass.set_index_buffer(bl.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..batch.indices.len() as u32, 0, 0..1);
            }
        }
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
        let Some(ref raw_doc) = world.scene.ui else {
            return false;
        };
        self.default_font_asset = world.ui_config.default_font_asset.clone();
        let doc = world.apply_ui_overrides(raw_doc);
        let bindings = world.ui_bindings();
        self.encode_document_slot_scaled_with_assets(
            device,
            queue,
            encoder,
            color_view,
            format,
            width,
            height,
            ui_scale,
            &doc,
            &world.scene.meta.strings,
            &bindings,
            hovered_id,
            pressed_id,
            0,
            Some(&world.scene.assets),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zulvox_ui::layout::glyph_advance_em;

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
            min: None,
            step: None,
            checked: None,
            options: Vec::new(),
            selected_index: None,
            placeholder: None,
            max_length: None,
            scroll_y: None,
            content_height: None,
            clip_rect: None,
            focusable: None,
            focus_neighbors: None,
            transitions: Vec::new(),
            offset_x: 0.0,
            offset_y: 0.0,
            slice: None,
            image_asset: None,
            font_asset: None,
            font_anti_alias: None,
            image_rendering: None,
            segments: None,
            segment_gap_px: None,
            orientation: None,
            segment_color: None,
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
        push_text(
            &mut v_i,
            &mut i_i,
            "iiii",
            &dummy_node,
            [0.0; 4],
            [1.0; 4],
            false,
        );

        let mut v_w = Vec::new();
        let mut i_w = Vec::new();
        push_text(
            &mut v_w,
            &mut i_w,
            "WWWW",
            &dummy_node,
            [0.0; 4],
            [1.0; 4],
            false,
        );

        let span_x = |verts: &[UiVertex]| -> f32 {
            let min_x = verts.iter().map(|v| v.pos[0]).fold(f32::INFINITY, f32::min);
            let max_x = verts
                .iter()
                .map(|v| v.pos[0])
                .fold(f32::NEG_INFINITY, f32::max);
            max_x - min_x
        };
        assert!(
            span_x(&v_i) < span_x(&v_w),
            "expected 'iiii' span ({}) < 'WWWW' span ({})",
            span_x(&v_i),
            span_x(&v_w)
        );
    }

    #[test]
    fn segmented_progress_bar_emits_expected_horizontal_and_vertical_quads() {
        use zulvox_contract::UiStyle;

        let make_doc = |orient: UiProgressOrientation| UiDocument {
            schema_version: 1,
            id: "seg_test".to_string(),
            name: "SegTest".to_string(),
            root: UiNode {
                id: "root".to_string(),
                kind: UiNodeKind::Container,
                style: UiStyle {
                    width: Some(200.0),
                    height: Some(200.0),
                    ..UiStyle::default()
                },
                children: vec![UiNode {
                    id: "bar".to_string(),
                    kind: UiNodeKind::ProgressBar,
                    value: Some(0.65), // floor(0.65 * 5) = 3 segments
                    max: Some(1.0),
                    segments: Some(5),
                    segment_gap_px: Some(4.0),
                    orientation: Some(orient),
                    segment_color: Some("#38bdf8".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(10.0),
                        top: Some(20.0),
                        width: Some(116.0), // 5 * 20 + 4 * 4 = 116
                        height: Some(116.0),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                }],
                ..UiNode::default()
            },
        };

        let empty = BTreeMap::new();
        let h_draws = build_ui_geometry(
            &make_doc(UiProgressOrientation::Horizontal),
            200.0,
            200.0,
            1.0,
            &empty,
            &empty,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0.0,
            None,
            None,
        );
        // 1 track background quad + 3 filled segment quads = 4 quads = 16 vertices
        let total_h_verts: usize = h_draws.iter().map(|d| d.verts.len()).sum();
        assert_eq!(
            total_h_verts, 16,
            "expected 1 track + 3 horizontal segment quads"
        );
        let seg0_x0 = h_draws[0].verts[4].pos[0];
        let seg2_x0 = h_draws[0].verts[12].pos[0];
        assert!((seg0_x0 - 10.0).abs() < 1e-3);
        assert!((seg2_x0 - (10.0 + 2.0 * 24.0)).abs() < 1e-3);

        let v_draws = build_ui_geometry(
            &make_doc(UiProgressOrientation::Vertical),
            200.0,
            200.0,
            1.0,
            &empty,
            &empty,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0.0,
            None,
            None,
        );
        let total_v_verts: usize = v_draws.iter().map(|d| d.verts.len()).sum();
        assert_eq!(
            total_v_verts, 16,
            "expected 1 track + 3 vertical segment quads"
        );
        // Bottom-to-top: segment 0 is at the bottom (y = 20 + 116 - 20 = 116), segment 1 higher up.
        let vseg0_y0 = v_draws[0].verts[4].pos[1];
        let vseg1_y0 = v_draws[0].verts[8].pos[1];
        assert!((vseg0_y0 - 116.0).abs() < 1e-3, "vseg0_y0={vseg0_y0}");
        assert!((vseg1_y0 - 92.0).abs() < 1e-3, "vseg1_y0={vseg1_y0}");
    }

    #[test]
    fn font_library_parses_font_json_and_bmfont_fnt_and_measures_metrics() {
        use zulvox_contract::{AssetKind, UiStyle};

        let dir = std::env::temp_dir().join(format!("zulvox-uifont-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("assets/fonts")).unwrap();

        let img = image::RgbaImage::from_pixel(64, 64, image::Rgba([255, 255, 255, 255]));
        img.save(dir.join("assets/fonts/atlas.png")).unwrap();

        std::fs::write(
            dir.join("assets/fonts/pixel.font.json"),
            r#"{
                "schemaVersion": 1,
                "texture": "atlas.png",
                "lineHeight": 16,
                "baseSize": 16,
                "antiAlias": false,
                "grid": {
                    "cellWidth": 8,
                    "cellHeight": 12,
                    "cols": 8,
                    "firstChar": 32,
                    "charCount": 95,
                    "advancePx": 10
                }
            }"#,
        )
        .unwrap();

        std::fs::write(
            dir.join("assets/fonts/bm.fnt"),
            "info face=\"BM\" size=16 bold=0 italic=0 smooth=0\n\
             common lineHeight=20 base=16 scaleW=64 scaleH=64 pages=1\n\
             page id=0 file=\"atlas.png\"\n\
             chars count=2\n\
             char id=65 x=0 y=0 width=10 height=14 xoffset=1 yoffset=2 xadvance=12 page=0 chnl=15\n\
             char id=66 x=10 y=0 width=10 height=14 xoffset=0 yoffset=2 xadvance=14 page=0 chnl=15\n",
        )
        .unwrap();

        let mut assets = BTreeMap::new();
        assets.insert(
            "pixel_font".to_string(),
            AssetDecl {
                kind: AssetKind::Font,
                path: "assets/fonts/pixel.font.json".to_string(),
            },
        );
        assets.insert(
            "bm_font".to_string(),
            AssetDecl {
                kind: AssetKind::Font,
                path: "assets/fonts/bm.fnt".to_string(),
            },
        );

        let lib = UiFontLibrary::new(Some(dir.clone()));
        lib.sync_assets(&assets);

        // .font.json at fontSize=32 (2x baseSize=16): "ABC" -> 3 * 10 * 2 = 60, height = 16 * 2 = 32.
        let m_json = lib.measure_text("ABC", 32.0, Some("pixel_font")).unwrap();
        assert!((m_json.0 - 60.0).abs() < 1e-3, "got {:?}", m_json);
        assert!((m_json.1 - 32.0).abs() < 1e-3, "got {:?}", m_json);

        // .fnt at fontSize=16: "AB" -> (12 + 14) = 26, height = 20.
        let m_fnt = lib.measure_text("AB", 16.0, Some("bm_font")).unwrap();
        assert!((m_fnt.0 - 26.0).abs() < 1e-3, "got {:?}", m_fnt);
        assert!((m_fnt.1 - 20.0).abs() < 1e-3, "got {:?}", m_fnt);

        // Path traversal must be rejected.
        assert!(
            lib.measure_text("AB", 16.0, Some("../secret.fnt"))
                .is_none()
        );

        // Layout integration with UiLayoutOptions.
        let doc = UiDocument {
            schema_version: 1,
            id: "f_doc".to_string(),
            name: "FontDoc".to_string(),
            root: UiNode {
                id: "root".to_string(),
                kind: UiNodeKind::Container,
                style: UiStyle {
                    align_items: Some("start".to_string()),
                    width: Some(200.0),
                    height: Some(100.0),
                    ..UiStyle::default()
                },
                children: vec![UiNode {
                    id: "lbl".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("AB".to_string()),
                    style: UiStyle {
                        font_size: Some(16.0),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                }],
                ..UiNode::default()
            },
        };
        let empty = BTreeMap::new();
        let res = layout_ui_with_options(
            &doc,
            200.0,
            100.0,
            &empty,
            &empty,
            &UiLayoutOptions {
                default_font_asset: Some("bm_font"),
                font_metrics: Some(&lib),
            },
        )
        .unwrap();
        let lbl = res.nodes.iter().find(|n| n.id == "lbl").unwrap();
        assert!((lbl.width - 26.0).abs() < 1e-3);
        assert!((lbl.height - 20.0).abs() < 1e-3);
        assert_eq!(lbl.font_asset.as_deref(), Some("bm_font"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
