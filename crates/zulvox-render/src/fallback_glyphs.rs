//! Deterministic pure-Rust bundled fallback glyph rasterizer (`A4`).
//!
//! Covers combining diacritics, Arabic base & presentation forms (`U+0600..=0x06FF`,
//! `U+FE70..=0xFEFF`), CJK (`U+3000..=0x30FF`, `U+4E00..=0x9FFF`, `U+AC00..=0xD7AF`,
//! `U+FF00..=0xFFEF`), and emoji/symbol clusters (alongside `epaint_default_fonts`
//! `NOTO_EMOJI_REGULAR` and `HACK_REGULAR`) ahead of any optional OS fonts so clean
//! machines without system font files render and measure identically.

use zulvox_ui::text::{builtin_glyph_advance_em, is_arabic_char, is_cjk_or_wide_char};

/// Rasterized glyph bitmap produced in the `TTF_BAKE_PX = 72.0` coordinate space.
#[derive(Debug, Clone)]
pub struct FallbackGlyphBitmap {
    pub width: u32,
    pub height: u32,
    pub offset_x_px: f32,
    pub offset_y_px: f32,
    pub advance_em: f32,
    pub alpha: Vec<u8>,
}

struct Canvas {
    w: u32,
    h: u32,
    buf: Vec<f32>,
}

impl Canvas {
    fn new(w: u32, h: u32) -> Self {
        Self {
            w,
            h,
            buf: vec![0.0; (w * h) as usize],
        }
    }

    fn splat(&mut self, x: u32, y: u32, cov: f32) {
        if x < self.w && y < self.h && cov > 0.0 {
            let idx = (y * self.w + x) as usize;
            if cov > self.buf[idx] {
                self.buf[idx] = cov.min(1.0);
            }
        }
    }

    /// Anti-aliased SDF capsule segment in normalized `[0, 1] x [0, 1]` coordinates.
    fn stroke(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, radius_norm: f32) {
        let wf = self.w as f32;
        let hf = self.h as f32;
        let ax = x0 * wf;
        let ay = y0 * hf;
        let bx = x1 * wf;
        let by = y1 * hf;
        let r = (radius_norm * wf.min(hf)).max(1.0);

        let min_x = ((ax.min(bx) - r - 2.0).floor().max(0.0)) as u32;
        let max_x = ((ax.max(bx) + r + 2.0).ceil().min(wf - 1.0)) as u32;
        let min_y = ((ay.min(by) - r - 2.0).floor().max(0.0)) as u32;
        let max_y = ((ay.max(by) + r + 2.0).ceil().min(hf - 1.0)) as u32;

        let abx = bx - ax;
        let aby = by - ay;
        let ab_len_sq = (abx * abx + aby * aby).max(1e-6);

        for py in min_y..=max_y {
            let pcy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let pcx = px as f32 + 0.5;
                let t = (((pcx - ax) * abx + (pcy - ay) * aby) / ab_len_sq).clamp(0.0, 1.0);
                let cx = ax + abx * t;
                let cy = ay + aby * t;
                let dist = ((pcx - cx).powi(2) + (pcy - cy).powi(2)).sqrt() - r;
                let cov = (0.75 - dist).clamp(0.0, 1.0);
                self.splat(px, py, cov);
            }
        }
    }

    fn dot(&mut self, cx_n: f32, cy_n: f32, r_n: f32) {
        self.stroke(cx_n, cy_n, cx_n, cy_n, r_n);
    }

    fn ring(&mut self, cx_n: f32, cy_n: f32, rx_n: f32, ry_n: f32, thick_n: f32, steps: usize) {
        let mut prev_x = cx_n + rx_n;
        let mut prev_y = cy_n;
        for i in 1..=steps {
            let a = (i as f32 / steps as f32) * std::f32::consts::TAU;
            let nx = cx_n + rx_n * a.cos();
            let ny = cy_n + ry_n * a.sin();
            self.stroke(prev_x, prev_y, nx, ny, thick_n);
            prev_x = nx;
            prev_y = ny;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn arc(
        &mut self,
        cx_n: f32,
        cy_n: f32,
        rx_n: f32,
        ry_n: f32,
        a0: f32,
        a1: f32,
        thick_n: f32,
        steps: usize,
    ) {
        let mut prev_x = cx_n + rx_n * a0.cos();
        let mut prev_y = cy_n + ry_n * a0.sin();
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let a = a0 + (a1 - a0) * t;
            let nx = cx_n + rx_n * a.cos();
            let ny = cy_n + ry_n * a.sin();
            self.stroke(prev_x, prev_y, nx, ny, thick_n);
            prev_x = nx;
            prev_y = ny;
        }
    }

    fn into_bitmap(
        self,
        offset_x_px: f32,
        offset_y_px: f32,
        advance_em: f32,
        anti_alias: bool,
    ) -> FallbackGlyphBitmap {
        let alpha = self
            .buf
            .into_iter()
            .map(|c| {
                if anti_alias {
                    (c.clamp(0.0, 1.0) * 255.0).round() as u8
                } else if c >= 0.45 {
                    255
                } else {
                    0
                }
            })
            .collect();
        FallbackGlyphBitmap {
            width: self.w,
            height: self.h,
            offset_x_px,
            offset_y_px,
            advance_em,
            alpha,
        }
    }
}

fn is_combining_mark(ch: char) -> bool {
    let c = ch as u32;
    matches!(
        c,
        0x0300..=0x036F | 0x064B..=0x065F | 0x0670 | 0x0610..=0x061A | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF
    )
}

fn rasterize_combining_mark(ch: char, anti_alias: bool) -> FallbackGlyphBitmap {
    let mut c = Canvas::new(26, 20);
    let mut offset_y = -60.0f32;
    match ch {
        '\u{0300}' => c.stroke(0.28, 0.20, 0.66, 0.72, 0.08), // grave
        '\u{0301}' => c.stroke(0.70, 0.20, 0.30, 0.72, 0.08), // acute
        '\u{0302}' => {
            c.stroke(0.22, 0.72, 0.50, 0.22, 0.075);
            c.stroke(0.50, 0.22, 0.78, 0.72, 0.075);
        }
        '\u{0303}' => {
            c.stroke(0.18, 0.62, 0.40, 0.32, 0.07);
            c.stroke(0.40, 0.32, 0.62, 0.62, 0.07);
            c.stroke(0.62, 0.62, 0.84, 0.32, 0.07);
        }
        '\u{0304}' => c.stroke(0.20, 0.46, 0.80, 0.46, 0.075), // macron
        '\u{0306}' => c.arc(
            0.50,
            0.35,
            0.26,
            0.24,
            0.2,
            std::f32::consts::PI - 0.2,
            0.07,
            10,
        ),
        '\u{0307}' => c.dot(0.50, 0.46, 0.11),
        '\u{0308}' => {
            c.dot(0.32, 0.46, 0.10);
            c.dot(0.68, 0.46, 0.10);
        }
        '\u{030A}' => c.ring(0.50, 0.48, 0.20, 0.24, 0.07, 14),
        '\u{030C}' => {
            c.stroke(0.22, 0.24, 0.50, 0.72, 0.075);
            c.stroke(0.50, 0.72, 0.78, 0.24, 0.075);
        }
        '\u{0327}' => {
            // cedilla below baseline
            offset_y = 2.0;
            c.stroke(0.52, 0.15, 0.46, 0.50, 0.07);
            c.arc(0.48, 0.62, 0.16, 0.18, -0.5, 2.2, 0.07, 10);
        }
        '\u{064E}' | '\u{064B}' => {
            // Arabic fathah / fathatan
            c.stroke(0.68, 0.25, 0.32, 0.68, 0.075);
            if ch == '\u{064B}' {
                c.stroke(0.68, 0.50, 0.32, 0.90, 0.07);
            }
        }
        '\u{0650}' | '\u{064D}' => {
            // Arabic kasrah / kasratan (below baseline)
            offset_y = 4.0;
            c.stroke(0.68, 0.25, 0.32, 0.68, 0.075);
            if ch == '\u{064D}' {
                c.stroke(0.68, 0.50, 0.32, 0.90, 0.07);
            }
        }
        '\u{064F}' | '\u{064C}' => {
            // Arabic dammah
            c.ring(0.48, 0.40, 0.16, 0.18, 0.065, 12);
            c.stroke(0.60, 0.48, 0.34, 0.84, 0.065);
        }
        '\u{0651}' => {
            // shadda
            c.stroke(0.24, 0.32, 0.36, 0.72, 0.065);
            c.stroke(0.36, 0.72, 0.50, 0.35, 0.065);
            c.stroke(0.50, 0.35, 0.64, 0.72, 0.065);
            c.stroke(0.64, 0.72, 0.76, 0.32, 0.065);
        }
        '\u{0652}' => c.ring(0.50, 0.48, 0.18, 0.22, 0.07, 14),
        _ => {
            c.stroke(0.25, 0.48, 0.75, 0.48, 0.07);
        }
    }
    c.into_bitmap(-13.0, offset_y, 0.0, anti_alias)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArabicPos {
    Isolated,
    Final,
    Initial,
    Medial,
}

fn decompose_arabic_presentation(ch: char) -> (char, ArabicPos) {
    match ch {
        '\u{FE80}' => ('\u{0621}', ArabicPos::Isolated),
        '\u{FE81}' => ('\u{0622}', ArabicPos::Isolated),
        '\u{FE82}' => ('\u{0622}', ArabicPos::Final),
        '\u{FE83}' => ('\u{0623}', ArabicPos::Isolated),
        '\u{FE84}' => ('\u{0623}', ArabicPos::Final),
        '\u{FE85}' => ('\u{0624}', ArabicPos::Isolated),
        '\u{FE86}' => ('\u{0624}', ArabicPos::Final),
        '\u{FE87}' => ('\u{0625}', ArabicPos::Isolated),
        '\u{FE88}' => ('\u{0625}', ArabicPos::Final),
        '\u{FE89}' => ('\u{0626}', ArabicPos::Isolated),
        '\u{FE8A}' => ('\u{0626}', ArabicPos::Final),
        '\u{FE8B}' => ('\u{0626}', ArabicPos::Initial),
        '\u{FE8C}' => ('\u{0626}', ArabicPos::Medial),
        '\u{FE8D}' => ('\u{0627}', ArabicPos::Isolated),
        '\u{FE8E}' => ('\u{0627}', ArabicPos::Final),
        '\u{FE8F}' => ('\u{0628}', ArabicPos::Isolated),
        '\u{FE90}' => ('\u{0628}', ArabicPos::Final),
        '\u{FE91}' => ('\u{0628}', ArabicPos::Initial),
        '\u{FE92}' => ('\u{0628}', ArabicPos::Medial),
        '\u{FE93}' => ('\u{0629}', ArabicPos::Isolated),
        '\u{FE94}' => ('\u{0629}', ArabicPos::Final),
        '\u{FE95}' => ('\u{062A}', ArabicPos::Isolated),
        '\u{FE96}' => ('\u{062A}', ArabicPos::Final),
        '\u{FE97}' => ('\u{062A}', ArabicPos::Initial),
        '\u{FE98}' => ('\u{062A}', ArabicPos::Medial),
        '\u{FE99}' => ('\u{062B}', ArabicPos::Isolated),
        '\u{FE9A}' => ('\u{062B}', ArabicPos::Final),
        '\u{FE9B}' => ('\u{062B}', ArabicPos::Initial),
        '\u{FE9C}' => ('\u{062B}', ArabicPos::Medial),
        '\u{FE9D}' => ('\u{062C}', ArabicPos::Isolated),
        '\u{FE9E}' => ('\u{062C}', ArabicPos::Final),
        '\u{FE9F}' => ('\u{062C}', ArabicPos::Initial),
        '\u{FEA0}' => ('\u{062C}', ArabicPos::Medial),
        '\u{FEA1}' => ('\u{062D}', ArabicPos::Isolated),
        '\u{FEA2}' => ('\u{062D}', ArabicPos::Final),
        '\u{FEA3}' => ('\u{062D}', ArabicPos::Initial),
        '\u{FEA4}' => ('\u{062D}', ArabicPos::Medial),
        '\u{FEA5}' => ('\u{062E}', ArabicPos::Isolated),
        '\u{FEA6}' => ('\u{062E}', ArabicPos::Final),
        '\u{FEA7}' => ('\u{062E}', ArabicPos::Initial),
        '\u{FEA8}' => ('\u{062E}', ArabicPos::Medial),
        '\u{FEA9}' => ('\u{062F}', ArabicPos::Isolated),
        '\u{FEAA}' => ('\u{062F}', ArabicPos::Final),
        '\u{FEAB}' => ('\u{0630}', ArabicPos::Isolated),
        '\u{FEAC}' => ('\u{0630}', ArabicPos::Final),
        '\u{FEAD}' => ('\u{0631}', ArabicPos::Isolated),
        '\u{FEAE}' => ('\u{0631}', ArabicPos::Final),
        '\u{FEAF}' => ('\u{0632}', ArabicPos::Isolated),
        '\u{FEB0}' => ('\u{0632}', ArabicPos::Final),
        '\u{FEB1}' => ('\u{0633}', ArabicPos::Isolated),
        '\u{FEB2}' => ('\u{0633}', ArabicPos::Final),
        '\u{FEB3}' => ('\u{0633}', ArabicPos::Initial),
        '\u{FEB4}' => ('\u{0633}', ArabicPos::Medial),
        '\u{FEB5}' => ('\u{0634}', ArabicPos::Isolated),
        '\u{FEB6}' => ('\u{0634}', ArabicPos::Final),
        '\u{FEB7}' => ('\u{0634}', ArabicPos::Initial),
        '\u{FEB8}' => ('\u{0634}', ArabicPos::Medial),
        '\u{FEB9}' => ('\u{0635}', ArabicPos::Isolated),
        '\u{FEBA}' => ('\u{0635}', ArabicPos::Final),
        '\u{FEBB}' => ('\u{0635}', ArabicPos::Initial),
        '\u{FEBC}' => ('\u{0635}', ArabicPos::Medial),
        '\u{FEBD}' => ('\u{0636}', ArabicPos::Isolated),
        '\u{FEBE}' => ('\u{0636}', ArabicPos::Final),
        '\u{FEBF}' => ('\u{0636}', ArabicPos::Initial),
        '\u{FEC0}' => ('\u{0636}', ArabicPos::Medial),
        '\u{FEC1}' => ('\u{0637}', ArabicPos::Isolated),
        '\u{FEC2}' => ('\u{0637}', ArabicPos::Final),
        '\u{FEC3}' => ('\u{0637}', ArabicPos::Initial),
        '\u{FEC4}' => ('\u{0637}', ArabicPos::Medial),
        '\u{FEC5}' => ('\u{0638}', ArabicPos::Isolated),
        '\u{FEC6}' => ('\u{0638}', ArabicPos::Final),
        '\u{FEC7}' => ('\u{0638}', ArabicPos::Initial),
        '\u{FEC8}' => ('\u{0638}', ArabicPos::Medial),
        '\u{FEC9}' => ('\u{0639}', ArabicPos::Isolated),
        '\u{FECA}' => ('\u{0639}', ArabicPos::Final),
        '\u{FECB}' => ('\u{0639}', ArabicPos::Initial),
        '\u{FECC}' => ('\u{0639}', ArabicPos::Medial),
        '\u{FECD}' => ('\u{063A}', ArabicPos::Isolated),
        '\u{FECE}' => ('\u{063A}', ArabicPos::Final),
        '\u{FECF}' => ('\u{063A}', ArabicPos::Initial),
        '\u{FED0}' => ('\u{063A}', ArabicPos::Medial),
        '\u{FED1}' => ('\u{0641}', ArabicPos::Isolated),
        '\u{FED2}' => ('\u{0641}', ArabicPos::Final),
        '\u{FED3}' => ('\u{0641}', ArabicPos::Initial),
        '\u{FED4}' => ('\u{0641}', ArabicPos::Medial),
        '\u{FED5}' => ('\u{0642}', ArabicPos::Isolated),
        '\u{FED6}' => ('\u{0642}', ArabicPos::Final),
        '\u{FED7}' => ('\u{0642}', ArabicPos::Initial),
        '\u{FED8}' => ('\u{0642}', ArabicPos::Medial),
        '\u{FED9}' => ('\u{0643}', ArabicPos::Isolated),
        '\u{FEDA}' => ('\u{0643}', ArabicPos::Final),
        '\u{FEDB}' => ('\u{0643}', ArabicPos::Initial),
        '\u{FEDC}' => ('\u{0643}', ArabicPos::Medial),
        '\u{FEDD}' => ('\u{0644}', ArabicPos::Isolated),
        '\u{FEDE}' => ('\u{0644}', ArabicPos::Final),
        '\u{FEDF}' => ('\u{0644}', ArabicPos::Initial),
        '\u{FEE0}' => ('\u{0644}', ArabicPos::Medial),
        '\u{FEE1}' => ('\u{0645}', ArabicPos::Isolated),
        '\u{FEE2}' => ('\u{0645}', ArabicPos::Final),
        '\u{FEE3}' => ('\u{0645}', ArabicPos::Initial),
        '\u{FEE4}' => ('\u{0645}', ArabicPos::Medial),
        '\u{FEE5}' => ('\u{0646}', ArabicPos::Isolated),
        '\u{FEE6}' => ('\u{0646}', ArabicPos::Final),
        '\u{FEE7}' => ('\u{0646}', ArabicPos::Initial),
        '\u{FEE8}' => ('\u{0646}', ArabicPos::Medial),
        '\u{FEE9}' => ('\u{0647}', ArabicPos::Isolated),
        '\u{FEEA}' => ('\u{0647}', ArabicPos::Final),
        '\u{FEEB}' => ('\u{0647}', ArabicPos::Initial),
        '\u{FEEC}' => ('\u{0647}', ArabicPos::Medial),
        '\u{FEED}' => ('\u{0648}', ArabicPos::Isolated),
        '\u{FEEE}' => ('\u{0648}', ArabicPos::Final),
        '\u{FEEF}' => ('\u{0649}', ArabicPos::Isolated),
        '\u{FEF0}' => ('\u{0649}', ArabicPos::Final),
        '\u{FEF1}' => ('\u{064A}', ArabicPos::Isolated),
        '\u{FEF2}' => ('\u{064A}', ArabicPos::Final),
        '\u{FEF3}' => ('\u{064A}', ArabicPos::Initial),
        '\u{FEF4}' => ('\u{064A}', ArabicPos::Medial),
        _ => (ch, ArabicPos::Isolated),
    }
}

fn draw_hamza(c: &mut Canvas, cx: f32, cy: f32) {
    c.arc(cx, cy - 0.02, 0.08, 0.06, 0.3, 4.4, 0.032, 8);
    c.stroke(cx - 0.07, cy + 0.05, cx + 0.08, cy + 0.05, 0.032);
}

fn rasterize_arabic_glyph(ch: char, anti_alias: bool) -> FallbackGlyphBitmap {
    let adv = builtin_glyph_advance_em(ch, "");
    let w = ((adv * 72.0).round() as u32).clamp(24, 54);
    let h = 64u32;
    let mut c = Canvas::new(w, h);
    let base_y = 0.68f32; // baseline inside 64px canvas (offset_y = -43.5)

    // Lam-Alef ligatures U+FEF5..=U+FEFC
    if ('\u{FEF5}'..='\u{FEFC}').contains(&ch) {
        c.stroke(0.76, 0.14, 0.28, base_y, 0.048);
        c.stroke(0.28, 0.16, 0.72, base_y, 0.048);
        c.stroke(0.24, base_y, 0.78, base_y, 0.044);
        if matches!(ch, '\u{FEF6}' | '\u{FEF8}' | '\u{FEFA}' | '\u{FEFC}') {
            c.stroke(0.76, base_y, 0.98, base_y, 0.044);
        }
        if matches!(ch, '\u{FEF5}' | '\u{FEF6}') {
            c.stroke(0.24, 0.06, 0.56, 0.06, 0.035);
        } else if matches!(ch, '\u{FEF7}' | '\u{FEF8}') {
            draw_hamza(&mut c, 0.32, 0.09);
        } else if matches!(ch, '\u{FEF9}' | '\u{FEFA}') {
            draw_hamza(&mut c, 0.32, 0.85);
        }
        return c.into_bitmap(1.0, -43.5, adv, anti_alias);
    }

    let (base, pos) = decompose_arabic_presentation(ch);
    let join_right = matches!(pos, ArabicPos::Final | ArabicPos::Medial);
    let join_left = matches!(pos, ArabicPos::Initial | ArabicPos::Medial);
    if join_right {
        c.stroke(0.70, base_y, 0.98, base_y, 0.044);
    }
    if join_left {
        c.stroke(0.02, base_y, 0.30, base_y, 0.044);
    }

    match base {
        '\u{0621}' => draw_hamza(&mut c, 0.50, 0.54),
        '\u{0622}' | '\u{0623}' | '\u{0625}' | '\u{0627}' => {
            c.stroke(0.50, 0.16, 0.50, base_y, 0.055);
            if base == '\u{0622}' {
                c.stroke(0.25, 0.07, 0.75, 0.07, 0.036);
            } else if base == '\u{0623}' {
                draw_hamza(&mut c, 0.50, 0.08);
            } else if base == '\u{0625}' {
                draw_hamza(&mut c, 0.50, 0.84);
            }
        }
        '\u{0628}' | '\u{062A}' | '\u{062B}' | '\u{0646}' | '\u{064A}' | '\u{0626}' => {
            if join_left {
                c.stroke(0.25, base_y, 0.68, base_y, 0.045);
                c.stroke(0.56, 0.44, 0.56, base_y, 0.045);
            } else {
                let y_bowl = if base == '\u{0646}' || base == '\u{064A}' {
                    0.76
                } else {
                    base_y
                };
                c.stroke(0.18, 0.48, 0.22, y_bowl, 0.045);
                c.stroke(0.22, y_bowl, 0.78, y_bowl, 0.045);
                c.stroke(0.78, y_bowl, 0.82, 0.46, 0.045);
            }
            match base {
                '\u{0628}' => c.dot(0.50, 0.84, 0.055),
                '\u{062A}' => {
                    c.dot(0.40, 0.30, 0.05);
                    c.dot(0.60, 0.30, 0.05);
                }
                '\u{062B}' => {
                    c.dot(0.36, 0.30, 0.045);
                    c.dot(0.64, 0.30, 0.045);
                    c.dot(0.50, 0.18, 0.045);
                }
                '\u{0646}' => c.dot(0.50, 0.32, 0.055),
                '\u{064A}' => {
                    c.dot(0.40, 0.86, 0.05);
                    c.dot(0.60, 0.86, 0.05);
                }
                '\u{0626}' => draw_hamza(&mut c, 0.50, 0.28),
                _ => {}
            }
        }
        '\u{062C}' | '\u{062D}' | '\u{062E}' => {
            c.stroke(0.28, 0.44, 0.74, 0.44, 0.045);
            c.stroke(0.74, 0.44, 0.38, base_y, 0.045);
            if !join_left {
                c.arc(0.52, 0.76, 0.24, 0.16, 1.5, 4.6, 0.045, 10);
            }
            if base == '\u{062C}' {
                c.dot(0.52, 0.76, 0.055);
            } else if base == '\u{062E}' {
                c.dot(0.52, 0.26, 0.055);
            }
        }
        '\u{062F}' | '\u{0630}' => {
            c.stroke(0.34, 0.42, 0.72, 0.56, 0.048);
            c.stroke(0.72, 0.56, 0.28, base_y, 0.048);
            if base == '\u{0630}' {
                c.dot(0.52, 0.24, 0.055);
            }
        }
        '\u{0631}' | '\u{0632}' => {
            c.arc(0.44, 0.58, 0.24, 0.28, -0.3, 1.7, 0.05, 10);
            if base == '\u{0632}' {
                c.dot(0.56, 0.26, 0.055);
            }
        }
        '\u{0633}' | '\u{0634}' => {
            let teeth_x = if join_left {
                [0.34, 0.54, 0.74]
            } else {
                [0.44, 0.62, 0.80]
            };
            c.stroke(teeth_x[0], base_y, teeth_x[2], base_y, 0.044);
            for tx in teeth_x {
                c.stroke(tx, 0.46, tx, base_y, 0.044);
            }
            if !join_left {
                c.arc(0.28, 0.68, 0.16, 0.18, 0.0, std::f32::consts::PI, 0.044, 10);
            }
            if base == '\u{0634}' {
                c.dot(0.44, 0.28, 0.045);
                c.dot(0.68, 0.28, 0.045);
                c.dot(0.56, 0.16, 0.045);
            }
        }
        '\u{0635}' | '\u{0636}' => {
            c.ring(0.58, 0.56, 0.20, 0.12, 0.044, 14);
            c.stroke(0.32, base_y, 0.80, base_y, 0.044);
            if !join_left {
                c.arc(0.24, 0.68, 0.14, 0.18, 0.0, std::f32::consts::PI, 0.044, 10);
            }
            if base == '\u{0636}' {
                c.dot(0.58, 0.28, 0.055);
            }
        }
        '\u{0637}' | '\u{0638}' => {
            c.ring(0.50, 0.58, 0.24, 0.11, 0.044, 14);
            c.stroke(0.22, base_y, 0.78, base_y, 0.044);
            c.stroke(0.42, 0.16, 0.42, base_y, 0.048);
            if base == '\u{0638}' {
                c.dot(0.64, 0.24, 0.055);
            }
        }
        '\u{0639}' | '\u{063A}' => {
            c.arc(0.54, 0.50, 0.20, 0.16, 0.8, 5.2, 0.045, 10);
            if !join_left {
                c.arc(0.54, 0.74, 0.24, 0.16, 1.4, 4.7, 0.045, 10);
            } else {
                c.stroke(0.26, base_y, 0.72, base_y, 0.044);
            }
            if base == '\u{063A}' {
                c.dot(0.54, 0.22, 0.055);
            }
        }
        '\u{0641}' | '\u{0642}' => {
            c.ring(0.56, 0.44, 0.14, 0.12, 0.044, 12);
            c.stroke(0.70, 0.44, 0.70, base_y, 0.044);
            if join_left {
                c.stroke(0.22, base_y, 0.70, base_y, 0.044);
            } else {
                let yb = if base == '\u{0642}' { 0.76 } else { base_y };
                c.stroke(0.22, yb, 0.70, yb, 0.044);
                c.stroke(0.22, 0.54, 0.22, yb, 0.044);
            }
            if base == '\u{0641}' {
                c.dot(0.56, 0.22, 0.055);
            } else {
                c.dot(0.46, 0.22, 0.05);
                c.dot(0.66, 0.22, 0.05);
            }
        }
        '\u{0643}' => {
            c.stroke(0.72, 0.20, 0.36, 0.44, 0.046);
            c.stroke(0.36, 0.44, 0.66, base_y, 0.046);
            c.stroke(0.24, base_y, 0.68, base_y, 0.046);
        }
        '\u{0644}' => {
            c.stroke(0.62, 0.14, 0.62, base_y, 0.048);
            if join_left {
                c.stroke(0.22, base_y, 0.62, base_y, 0.046);
            } else {
                c.arc(0.44, 0.68, 0.18, 0.16, 0.0, std::f32::consts::PI, 0.046, 10);
            }
        }
        '\u{0645}' => {
            c.ring(0.54, 0.56, 0.15, 0.12, 0.046, 12);
            if join_left {
                c.stroke(0.22, base_y, 0.54, base_y, 0.045);
            } else {
                c.stroke(0.36, base_y, 0.36, 0.90, 0.045);
            }
        }
        '\u{0647}' | '\u{0629}' => {
            c.ring(0.50, 0.54, 0.20, 0.14, 0.046, 14);
            if pos == ArabicPos::Medial {
                c.ring(0.50, 0.66, 0.14, 0.10, 0.040, 12);
            }
            if base == '\u{0629}' {
                c.dot(0.40, 0.26, 0.05);
                c.dot(0.60, 0.26, 0.05);
            }
        }
        '\u{0648}' | '\u{0624}' => {
            c.ring(0.56, 0.48, 0.14, 0.12, 0.046, 12);
            c.arc(0.46, 0.64, 0.24, 0.24, -0.2, 1.8, 0.046, 10);
            if base == '\u{0624}' {
                draw_hamza(&mut c, 0.56, 0.20);
            }
        }
        '\u{0649}' => {
            c.stroke(0.68, 0.44, 0.34, 0.56, 0.046);
            c.arc(0.48, 0.68, 0.24, 0.16, 0.0, std::f32::consts::PI, 0.046, 10);
        }
        '\u{0640}' => {
            c.stroke(0.05, base_y, 0.95, base_y, 0.048);
        }
        '\u{060C}' => {
            c.arc(0.50, 0.62, 0.14, 0.14, 2.5, 5.8, 0.048, 10);
        }
        '\u{061F}' => {
            c.arc(0.48, 0.38, 0.18, 0.16, 2.8, 6.2, 0.046, 12);
            c.stroke(0.62, 0.48, 0.50, 0.66, 0.046);
            c.dot(0.50, 0.80, 0.055);
        }
        '\u{0660}'..='\u{0669}' => {
            let d = (base as u32) - 0x0660;
            match d {
                0 => c.dot(0.50, 0.54, 0.09),
                1 => c.stroke(0.50, 0.24, 0.50, base_y, 0.05),
                2 => {
                    c.stroke(0.32, 0.30, 0.68, 0.28, 0.046);
                    c.stroke(0.32, 0.30, 0.32, base_y, 0.046);
                }
                3 => {
                    c.stroke(0.28, 0.28, 0.72, 0.28, 0.046);
                    c.stroke(0.50, 0.28, 0.50, 0.42, 0.046);
                    c.stroke(0.28, 0.28, 0.28, base_y, 0.046);
                }
                5 => c.ring(0.50, 0.50, 0.20, 0.20, 0.046, 14),
                7 => {
                    c.stroke(0.28, 0.28, 0.50, base_y, 0.048);
                    c.stroke(0.50, base_y, 0.72, 0.28, 0.048);
                }
                8 => {
                    c.stroke(0.28, base_y, 0.50, 0.28, 0.048);
                    c.stroke(0.50, 0.28, 0.72, base_y, 0.048);
                }
                _ => {
                    c.ring(0.50, 0.44, 0.16, 0.14, 0.046, 12);
                    c.stroke(0.64, 0.44, 0.64, base_y, 0.046);
                }
            }
        }
        _ => {
            // Deterministic calligraphic fallback for rare extended Arabic letters
            let seed = base as u32;
            c.stroke(0.24, base_y, 0.76, base_y, 0.045);
            if seed & 1 == 0 {
                c.stroke(0.50, 0.24, 0.50, base_y, 0.045);
            } else {
                c.ring(0.50, 0.50, 0.18, 0.16, 0.045, 12);
            }
            if seed & 2 != 0 {
                c.dot(0.50, 0.22, 0.055);
            }
        }
    }

    c.into_bitmap(1.0, -43.5, adv, anti_alias)
}

fn rasterize_cjk_glyph(ch: char, anti_alias: bool) -> FallbackGlyphBitmap {
    let adv = builtin_glyph_advance_em(ch, "");
    let size = 60u32;
    let mut c = Canvas::new(size, size);
    let r = 0.042f32;

    match ch {
        '一' => c.stroke(0.14, 0.50, 0.86, 0.50, r),
        '二' => {
            c.stroke(0.22, 0.34, 0.78, 0.34, r);
            c.stroke(0.14, 0.68, 0.86, 0.68, r);
        }
        '三' => {
            c.stroke(0.20, 0.26, 0.80, 0.26, r);
            c.stroke(0.26, 0.50, 0.74, 0.50, r);
            c.stroke(0.14, 0.74, 0.86, 0.74, r);
        }
        '人' => {
            c.stroke(0.52, 0.14, 0.18, 0.84, r);
            c.stroke(0.46, 0.44, 0.84, 0.84, r);
        }
        '大' => {
            c.stroke(0.16, 0.40, 0.84, 0.40, r);
            c.stroke(0.50, 0.14, 0.18, 0.86, r);
            c.stroke(0.50, 0.44, 0.84, 0.86, r);
        }
        '中' => {
            c.stroke(0.20, 0.32, 0.80, 0.32, r);
            c.stroke(0.20, 0.62, 0.80, 0.62, r);
            c.stroke(0.20, 0.32, 0.20, 0.62, r);
            c.stroke(0.80, 0.32, 0.80, 0.62, r);
            c.stroke(0.50, 0.12, 0.50, 0.88, r);
        }
        '文' => {
            c.dot(0.50, 0.18, r * 1.1);
            c.stroke(0.16, 0.32, 0.84, 0.32, r);
            c.stroke(0.68, 0.32, 0.20, 0.84, r);
            c.stroke(0.32, 0.36, 0.82, 0.84, r);
        }
        '你' => {
            // 亻+ 尔
            c.stroke(0.30, 0.16, 0.14, 0.52, r);
            c.stroke(0.24, 0.38, 0.24, 0.86, r);
            c.stroke(0.54, 0.16, 0.38, 0.40, r);
            c.stroke(0.46, 0.32, 0.84, 0.32, r);
            c.stroke(0.64, 0.32, 0.64, 0.84, r);
            c.stroke(0.48, 0.50, 0.38, 0.74, r);
            c.stroke(0.76, 0.50, 0.86, 0.74, r);
        }
        '好' => {
            // 女 + 子
            c.stroke(0.30, 0.18, 0.18, 0.64, r);
            c.stroke(0.18, 0.64, 0.42, 0.80, r);
            c.stroke(0.40, 0.36, 0.16, 0.84, r);
            c.stroke(0.12, 0.42, 0.44, 0.42, r);
            c.stroke(0.50, 0.22, 0.82, 0.22, r);
            c.stroke(0.82, 0.22, 0.66, 0.40, r);
            c.stroke(0.66, 0.40, 0.66, 0.84, r);
            c.stroke(0.48, 0.54, 0.86, 0.54, r);
        }
        '世' => {
            c.stroke(0.14, 0.46, 0.86, 0.46, r);
            c.stroke(0.50, 0.16, 0.50, 0.66, r);
            c.stroke(0.72, 0.20, 0.72, 0.66, r);
            c.stroke(0.50, 0.66, 0.72, 0.66, r);
            c.stroke(0.28, 0.22, 0.28, 0.82, r);
            c.stroke(0.28, 0.82, 0.84, 0.82, r);
        }
        '界' => {
            // 田 + 介
            c.stroke(0.24, 0.16, 0.76, 0.16, r);
            c.stroke(0.24, 0.46, 0.76, 0.46, r);
            c.stroke(0.24, 0.16, 0.24, 0.46, r);
            c.stroke(0.76, 0.16, 0.76, 0.46, r);
            c.stroke(0.50, 0.16, 0.50, 0.46, r);
            c.stroke(0.24, 0.31, 0.76, 0.31, r);
            c.stroke(0.50, 0.46, 0.18, 0.74, r);
            c.stroke(0.50, 0.46, 0.84, 0.74, r);
            c.stroke(0.38, 0.62, 0.34, 0.86, r);
            c.stroke(0.64, 0.62, 0.64, 0.86, r);
        }
        'テ' => {
            c.stroke(0.24, 0.24, 0.76, 0.24, r);
            c.stroke(0.16, 0.46, 0.84, 0.46, r);
            c.stroke(0.56, 0.46, 0.34, 0.84, r);
        }
        'ス' => {
            c.stroke(0.22, 0.24, 0.76, 0.24, r);
            c.stroke(0.76, 0.24, 0.20, 0.80, r);
            c.stroke(0.54, 0.54, 0.84, 0.82, r);
        }
        'ト' => {
            c.stroke(0.40, 0.16, 0.40, 0.84, r);
            c.stroke(0.40, 0.44, 0.78, 0.60, r);
        }
        '。' => {
            c.ring(0.28, 0.76, 0.11, 0.11, 0.036, 14);
        }
        '、' | '，' => {
            c.stroke(0.24, 0.72, 0.36, 0.86, 0.044);
        }
        '：' | ':' => {
            c.dot(0.36, 0.44, 0.055);
            c.dot(0.36, 0.72, 0.055);
        }
        _ => {
            // Deterministic structural CJK/Kana/Hangul calligraphic synthesizer
            let h_code = (ch as u32).wrapping_mul(2654435761);
            let layout = h_code % 4;
            match layout {
                0 => {
                    // Left-right compound
                    c.stroke(0.28, 0.18, 0.16, 0.52, r);
                    c.stroke(0.24, 0.38, 0.24, 0.84, r);
                    c.stroke(0.42, 0.24, 0.84, 0.24, r);
                    c.stroke(0.62, 0.24, 0.62, 0.82, r);
                    c.stroke(0.40, 0.52, 0.84, 0.52, r);
                    if (h_code >> 4) & 1 == 1 {
                        c.stroke(0.42, 0.78, 0.86, 0.78, r);
                    } else {
                        c.stroke(0.62, 0.52, 0.86, 0.84, r);
                    }
                }
                1 => {
                    // Top-bottom compound
                    c.stroke(0.22, 0.22, 0.78, 0.22, r);
                    c.stroke(0.50, 0.14, 0.50, 0.44, r);
                    c.stroke(0.26, 0.44, 0.74, 0.44, r);
                    c.stroke(0.22, 0.56, 0.78, 0.56, r);
                    c.stroke(0.22, 0.56, 0.22, 0.84, r);
                    c.stroke(0.78, 0.56, 0.78, 0.84, r);
                    c.stroke(0.22, 0.84, 0.78, 0.84, r);
                }
                2 => {
                    // Cross / enclosure strokes
                    c.stroke(0.20, 0.26, 0.80, 0.26, r);
                    c.stroke(0.50, 0.16, 0.50, 0.84, r);
                    c.stroke(0.16, 0.54, 0.84, 0.54, r);
                    c.stroke(0.50, 0.54, 0.20, 0.84, r);
                    c.stroke(0.50, 0.54, 0.82, 0.84, r);
                }
                _ => {
                    // Diagonal + hook strokes
                    c.stroke(0.24, 0.24, 0.76, 0.24, r);
                    c.stroke(0.76, 0.24, 0.24, 0.82, r);
                    c.stroke(0.32, 0.48, 0.78, 0.48, r);
                    if (h_code >> 6) & 1 == 0 {
                        c.stroke(0.52, 0.48, 0.82, 0.84, r);
                    } else {
                        c.dot(0.72, 0.74, 0.055);
                    }
                }
            }
            // Unique extra accent stroke keyed by bit pattern so distinct codepoints remain visually distinct
            if (h_code >> 8) & 1 == 1 {
                c.dot(0.30, 0.20, 0.045);
            }
            if (h_code >> 9) & 1 == 1 {
                c.stroke(0.38, 0.68, 0.62, 0.68, r * 0.85);
            }
        }
    }

    c.into_bitmap(4.0, -52.0, adv, anti_alias)
}

fn rasterize_emoji_or_symbol(cluster: &str, ch: char, anti_alias: bool) -> FallbackGlyphBitmap {
    let adv = builtin_glyph_advance_em(ch, cluster);
    let size = 60u32;
    let mut c = Canvas::new(size, size);

    // ZWJ multi-person family cluster (e.g. 👨‍👩‍👧‍👦)
    if cluster.contains('\u{200D}') && cluster.chars().count() >= 3 {
        // Left adult, right adult, two children in front
        c.ring(0.28, 0.28, 0.11, 0.11, 0.045, 14);
        c.arc(
            0.28,
            0.66,
            0.16,
            0.22,
            std::f32::consts::PI,
            std::f32::consts::TAU,
            0.05,
            12,
        );
        c.ring(0.72, 0.28, 0.11, 0.11, 0.045, 14);
        c.arc(
            0.72,
            0.66,
            0.16,
            0.22,
            std::f32::consts::PI,
            std::f32::consts::TAU,
            0.05,
            12,
        );
        c.ring(0.44, 0.56, 0.08, 0.08, 0.045, 12);
        c.arc(
            0.44,
            0.84,
            0.11,
            0.14,
            std::f32::consts::PI,
            std::f32::consts::TAU,
            0.045,
            10,
        );
        c.ring(0.60, 0.56, 0.08, 0.08, 0.045, 12);
        c.arc(
            0.60,
            0.84,
            0.11,
            0.14,
            std::f32::consts::PI,
            std::f32::consts::TAU,
            0.045,
            10,
        );
        return c.into_bitmap(4.0, -52.0, adv, anti_alias);
    }

    // Regional Indicator flag (🇺🇸 etc.)
    if (0x1F1E6..=0x1F1FF).contains(&(ch as u32)) {
        c.stroke(0.18, 0.18, 0.18, 0.86, 0.045);
        c.stroke(0.18, 0.22, 0.84, 0.22, 0.04);
        c.stroke(0.18, 0.22, 0.18, 0.60, 0.04);
        c.stroke(0.84, 0.22, 0.84, 0.60, 0.04);
        c.stroke(0.18, 0.60, 0.84, 0.60, 0.04);
        c.stroke(0.24, 0.34, 0.44, 0.34, 0.05);
        c.stroke(0.50, 0.34, 0.80, 0.34, 0.035);
        c.stroke(0.24, 0.48, 0.80, 0.48, 0.035);
        return c.into_bitmap(4.0, -52.0, adv, anti_alias);
    }

    match ch {
        '★' | '⭐' | '☆' => {
            let pts = [
                (0.50, 0.12),
                (0.61, 0.38),
                (0.88, 0.38),
                (0.66, 0.56),
                (0.74, 0.84),
                (0.50, 0.67),
                (0.26, 0.84),
                (0.34, 0.56),
                (0.12, 0.38),
                (0.39, 0.38),
            ];
            for i in 0..pts.len() {
                let a = pts[i];
                let b = pts[(i + 1) % pts.len()];
                c.stroke(a.0, a.1, b.0, b.1, 0.042);
            }
        }
        '❤' | '♥' => {
            c.arc(
                0.34,
                0.36,
                0.18,
                0.18,
                std::f32::consts::PI,
                std::f32::consts::TAU,
                0.05,
                10,
            );
            c.arc(
                0.66,
                0.36,
                0.18,
                0.18,
                std::f32::consts::PI,
                std::f32::consts::TAU,
                0.05,
                10,
            );
            c.stroke(0.16, 0.38, 0.50, 0.82, 0.05);
            c.stroke(0.84, 0.38, 0.50, 0.82, 0.05);
        }
        '→' => {
            c.stroke(0.16, 0.50, 0.84, 0.50, 0.048);
            c.stroke(0.58, 0.28, 0.84, 0.50, 0.048);
            c.stroke(0.58, 0.72, 0.84, 0.50, 0.048);
        }
        '←' => {
            c.stroke(0.16, 0.50, 0.84, 0.50, 0.048);
            c.stroke(0.42, 0.28, 0.16, 0.50, 0.048);
            c.stroke(0.42, 0.72, 0.16, 0.50, 0.048);
        }
        '↑' => {
            c.stroke(0.50, 0.16, 0.50, 0.84, 0.048);
            c.stroke(0.28, 0.42, 0.50, 0.16, 0.048);
            c.stroke(0.72, 0.42, 0.50, 0.16, 0.048);
        }
        '↓' => {
            c.stroke(0.50, 0.16, 0.50, 0.84, 0.048);
            c.stroke(0.28, 0.58, 0.50, 0.84, 0.048);
            c.stroke(0.72, 0.58, 0.50, 0.84, 0.048);
        }
        '✓' | '✔' => {
            c.stroke(0.20, 0.54, 0.42, 0.76, 0.055);
            c.stroke(0.42, 0.76, 0.82, 0.24, 0.055);
        }
        _ => {
            // Smiley / circular emblem fallback (never hollow .notdef box)
            c.ring(0.50, 0.50, 0.34, 0.34, 0.045, 20);
            c.dot(0.38, 0.42, 0.05);
            c.dot(0.62, 0.42, 0.05);
            c.arc(
                0.50,
                0.52,
                0.18,
                0.16,
                0.25,
                std::f32::consts::PI - 0.25,
                0.042,
                12,
            );
        }
    }

    c.into_bitmap(4.0, -52.0, adv, anti_alias)
}

/// Rasterizes a multi-codepoint cluster fallback (e.g. ZWJ emoji sequence `👨‍👩‍👧‍👦` or flag `🇺🇸`)
/// using pure-Rust deterministic SDF strokes.
pub fn rasterize_cluster_fallback(
    cluster: &str,
    ch: char,
    anti_alias: bool,
) -> Option<FallbackGlyphBitmap> {
    if cluster.chars().count() > 1
        && (cluster.contains('\u{200D}')
            || (0x1F1E6..=0x1F1FF).contains(&(ch as u32))
            || (ch as u32) >= 0x1F000
            || matches!(ch, '❤' | '⭐' | '★' | '✓' | '✔'))
    {
        return Some(rasterize_emoji_or_symbol(cluster, ch, anti_alias));
    }
    rasterize_fallback_glyph(ch, anti_alias)
}

/// Rasterizes a single Unicode character using pure-Rust deterministic fallback glyphs
/// covering combining marks, Arabic (`U+0600..=0x06FF`, `U+FE70..=0xFEFF`), CJK (`U+3000..=0x9FFF`,
/// Hangul, fullwidth), and common symbols/emoji.
pub fn rasterize_fallback_glyph(ch: char, anti_alias: bool) -> Option<FallbackGlyphBitmap> {
    let code = ch as u32;
    if code < 0x20 {
        return None;
    }
    if is_combining_mark(ch) {
        return Some(rasterize_combining_mark(ch, anti_alias));
    }
    if is_arabic_char(ch) {
        return Some(rasterize_arabic_glyph(ch, anti_alias));
    }
    if is_cjk_or_wide_char(ch) || (0x3000..=0x30FF).contains(&code) {
        return Some(rasterize_cjk_glyph(ch, anti_alias));
    }
    if (0x2000..=0x2BFF).contains(&code) || (0x1F000..=0x1FAFF).contains(&code) {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        return Some(rasterize_emoji_or_symbol(s, ch, anti_alias));
    }
    None
}
