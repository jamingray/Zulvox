use std::io::Cursor;
use std::path::Path;

use image::{ImageFormat, Rgba, RgbaImage};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use serde::{Deserialize, Serialize};

use crate::{ProcgenError, rng_f32, write_bytes};

pub const TEXTURE_KINDS: &[&str] = &[
    "brick-tileset",
    "dungeon-tileset",
    "grass-tileset",
    "checker",
    "sprite-hero",
    "sprite-key",
    "sprite-door",
    "sprite-flag",
    "noise",
];

const MAX_DIM: u32 = 4096;

pub fn list_texture_kinds() -> &'static [&'static str] {
    TEXTURE_KINDS
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextureGenSpec {
    pub kind: String,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accent_color: Option<String>,
}

impl Default for TextureGenSpec {
    fn default() -> Self {
        Self {
            kind: "checker".to_string(),
            seed: 1,
            width: 64,
            height: 64,
            primary_color: None,
            secondary_color: None,
            accent_color: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeneratedTexture {
    pub kind: String,
    pub width: u32,
    pub height: u32,
    pub png_bytes: Vec<u8>,
}

pub fn generate_texture(spec: &TextureGenSpec) -> Result<GeneratedTexture, ProcgenError> {
    if !TEXTURE_KINDS.contains(&spec.kind.as_str()) {
        return Err(ProcgenError::UnknownTextureKind(
            spec.kind.clone(),
            TEXTURE_KINDS.join(", "),
        ));
    }
    let (def_w, def_h) = default_dims(&spec.kind);
    let width = if spec.width == 0 { def_w } else { spec.width };
    let height = if spec.height == 0 { def_h } else { spec.height };
    if width > MAX_DIM || height > MAX_DIM {
        return Err(ProcgenError::InvalidDimensions {
            width,
            height,
            reason: format!("dimensions must not exceed {MAX_DIM}x{MAX_DIM}"),
        });
    }

    let (def_p, def_s, def_a) = default_palette(&spec.kind);
    let primary = match spec.primary_color.as_deref() {
        Some(c) => parse_hex_rgba(c)?,
        None => def_p,
    };
    let secondary = match spec.secondary_color.as_deref() {
        Some(c) => parse_hex_rgba(c)?,
        None => def_s,
    };
    let accent = match spec.accent_color.as_deref() {
        Some(c) => parse_hex_rgba(c)?,
        None => def_a,
    };

    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);
    let img = match spec.kind.as_str() {
        "brick-tileset" => render_tileset(
            width,
            height,
            TilesetTheme::Brick,
            primary,
            secondary,
            accent,
            &mut rng,
        ),
        "dungeon-tileset" => render_tileset(
            width,
            height,
            TilesetTheme::Dungeon,
            primary,
            secondary,
            accent,
            &mut rng,
        ),
        "grass-tileset" => render_tileset(
            width,
            height,
            TilesetTheme::Grass,
            primary,
            secondary,
            accent,
            &mut rng,
        ),
        "checker" => render_checker(width, height, primary, secondary, accent, &mut rng),
        "sprite-hero" => render_sprite(
            width,
            height,
            SpriteKind::Hero,
            primary,
            secondary,
            accent,
            &mut rng,
        ),
        "sprite-key" => render_sprite(
            width,
            height,
            SpriteKind::Key,
            primary,
            secondary,
            accent,
            &mut rng,
        ),
        "sprite-door" => render_sprite(
            width,
            height,
            SpriteKind::Door,
            primary,
            secondary,
            accent,
            &mut rng,
        ),
        "sprite-flag" => render_sprite(
            width,
            height,
            SpriteKind::Flag,
            primary,
            secondary,
            accent,
            &mut rng,
        ),
        "noise" => render_noise(width, height, primary, secondary, accent, &mut rng),
        _ => unreachable!(),
    };

    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;

    Ok(GeneratedTexture {
        kind: spec.kind.clone(),
        width,
        height,
        png_bytes,
    })
}

pub fn write_texture_png(
    spec: &TextureGenSpec,
    out_path: &Path,
) -> Result<GeneratedTexture, ProcgenError> {
    let generated = generate_texture(spec)?;
    write_bytes(out_path, &generated.png_bytes)?;
    Ok(generated)
}

fn default_dims(kind: &str) -> (u32, u32) {
    match kind {
        "brick-tileset" | "dungeon-tileset" | "grass-tileset" => (64, 32),
        "sprite-hero" | "sprite-key" | "sprite-door" | "sprite-flag" => (16, 16),
        _ => (64, 64),
    }
}

fn default_palette(kind: &str) -> ([u8; 4], [u8; 4], [u8; 4]) {
    match kind {
        "brick-tileset" => ([181, 82, 57, 255], [107, 76, 61, 255], [238, 198, 108, 255]),
        "dungeon-tileset" => ([74, 85, 104, 255], [40, 48, 64, 255], [79, 209, 197, 255]),
        "grass-tileset" => ([78, 154, 69, 255], [116, 82, 56, 255], [244, 204, 89, 255]),
        "checker" => ([220, 224, 232, 255], [64, 72, 88, 255], [96, 165, 250, 255]),
        "sprite-hero" => ([66, 165, 245, 255], [52, 62, 78, 255], [250, 204, 21, 255]),
        "sprite-key" => (
            [245, 197, 66, 255],
            [148, 102, 22, 255],
            [255, 244, 179, 255],
        ),
        "sprite-door" => ([139, 90, 56, 255], [66, 48, 38, 255], [242, 196, 84, 255]),
        "sprite-flag" => (
            [230, 72, 72, 255],
            [160, 170, 184, 255],
            [255, 222, 89, 255],
        ),
        "noise" => (
            [128, 148, 176, 255],
            [32, 40, 56, 255],
            [220, 232, 248, 255],
        ),
        _ => ([200, 200, 200, 255], [64, 64, 64, 255], [255, 192, 64, 255]),
    }
}

fn parse_hex_rgba(s: &str) -> Result<[u8; 4], ProcgenError> {
    let raw = s.trim().trim_start_matches('#');
    let parse_nibble = |i: usize| -> Result<u8, ProcgenError> {
        let ch = raw
            .get(i..i + 1)
            .ok_or_else(|| ProcgenError::InvalidColor(s.to_string()))?;
        let d =
            u8::from_str_radix(ch, 16).map_err(|_| ProcgenError::InvalidColor(s.to_string()))?;
        Ok(d * 17)
    };
    let parse_byte = |i: usize| -> Result<u8, ProcgenError> {
        let pair = raw
            .get(i..i + 2)
            .ok_or_else(|| ProcgenError::InvalidColor(s.to_string()))?;
        u8::from_str_radix(pair, 16).map_err(|_| ProcgenError::InvalidColor(s.to_string()))
    };
    match raw.len() {
        3 => Ok([parse_nibble(0)?, parse_nibble(1)?, parse_nibble(2)?, 255]),
        4 => Ok([
            parse_nibble(0)?,
            parse_nibble(1)?,
            parse_nibble(2)?,
            parse_nibble(3)?,
        ]),
        6 => Ok([parse_byte(0)?, parse_byte(2)?, parse_byte(4)?, 255]),
        8 => Ok([
            parse_byte(0)?,
            parse_byte(2)?,
            parse_byte(4)?,
            parse_byte(6)?,
        ]),
        _ => Err(ProcgenError::InvalidColor(s.to_string())),
    }
}

fn shade(c: [u8; 4], factor: f32) -> [u8; 4] {
    [
        ((c[0] as f32) * factor).round().clamp(0.0, 255.0) as u8,
        ((c[1] as f32) * factor).round().clamp(0.0, 255.0) as u8,
        ((c[2] as f32) * factor).round().clamp(0.0, 255.0) as u8,
        c[3],
    ]
}

fn lerp_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    [
        ((a[0] as f32) + ((b[0] as f32) - (a[0] as f32)) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        ((a[1] as f32) + ((b[1] as f32) - (a[1] as f32)) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        ((a[2] as f32) + ((b[2] as f32) - (a[2] as f32)) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        ((a[3] as f32) + ((b[3] as f32) - (a[3] as f32)) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

#[derive(Clone, Copy)]
enum TilesetTheme {
    Brick,
    Dungeon,
    Grass,
}

/// Generates a 4x2 grid of 16x16 pixel-art tiles (default 64x32), matching `zulvox-render`:
/// tile 0=wall `#`, 1=floor `.`, 2=platform `=`, 3=emblem `*`, 4..7=accent variants.
fn render_tileset(
    width: u32,
    height: u32,
    theme: TilesetTheme,
    primary: [u8; 4],
    secondary: [u8; 4],
    accent: [u8; 4],
    rng: &mut ChaCha8Rng,
) -> RgbaImage {
    let mut atlas = RgbaImage::new(64, 32);
    for tile_idx in 0u32..8u32 {
        let tx = (tile_idx % 4) * 16;
        let ty = (tile_idx / 4) * 16;
        for ly in 0u32..16u32 {
            for lx in 0u32..16u32 {
                let jitter = (rng_f32(rng) - 0.5) * 0.14;
                let px = match (theme, tile_idx) {
                    // Tile 0: Wall `#`
                    (TilesetTheme::Brick, 0) => {
                        brick_wall_px(lx, ly, primary, secondary, jitter, false)
                    }
                    (TilesetTheme::Dungeon, 0) => {
                        dungeon_wall_px(lx, ly, primary, secondary, jitter, false)
                    }
                    (TilesetTheme::Grass, 0) => {
                        grass_wall_px(lx, ly, primary, secondary, jitter, false)
                    }

                    // Tile 1: Floor `.`
                    (TilesetTheme::Brick, 1) => floor_stone_px(lx, ly, secondary, primary, jitter),
                    (TilesetTheme::Dungeon, 1) => {
                        floor_stone_px(lx, ly, secondary, shade(primary, 0.85), jitter)
                    }
                    (TilesetTheme::Grass, 1) => {
                        grass_floor_px(lx, ly, primary, accent, jitter, false)
                    }

                    // Tile 2: Platform `=`
                    (TilesetTheme::Brick, 2) => {
                        platform_px(lx, ly, shade(primary, 1.05), secondary, accent, jitter)
                    }
                    (TilesetTheme::Dungeon, 2) => {
                        platform_px(lx, ly, primary, shade(secondary, 0.72), accent, jitter)
                    }
                    (TilesetTheme::Grass, 2) => {
                        grass_platform_px(lx, ly, primary, secondary, jitter)
                    }

                    // Tile 3: Emblem `*`
                    (_, 3) => emblem_px(lx, ly, primary, secondary, accent, jitter),

                    // Tile 4: Weathered/cracked wall variant
                    (TilesetTheme::Brick, 4) => {
                        brick_wall_px(lx, ly, shade(primary, 0.90), secondary, jitter, true)
                    }
                    (TilesetTheme::Dungeon, 4) => {
                        dungeon_wall_px(lx, ly, shade(primary, 0.92), secondary, jitter, true)
                    }
                    (TilesetTheme::Grass, 4) => {
                        grass_wall_px(lx, ly, primary, secondary, jitter, true)
                    }

                    // Tile 5: Accent floor variant
                    (TilesetTheme::Grass, 5) => {
                        grass_floor_px(lx, ly, shade(primary, 1.06), accent, jitter, true)
                    }
                    (_, 5) => grate_or_moss_floor_px(lx, ly, secondary, accent, jitter),

                    // Tile 6: Trim/pillar block variant
                    (_, 6) => trim_block_px(lx, ly, primary, secondary, accent, jitter),

                    // Tile 7: Recessed dark alcove variant
                    (_, 7) => alcove_px(lx, ly, primary, secondary, accent, jitter),
                    _ => primary,
                };
                atlas.put_pixel(tx + lx, ty + ly, Rgba(px));
            }
        }
    }
    scale_nearest(&atlas, width, height)
}

fn brick_wall_px(
    lx: u32,
    ly: u32,
    brick: [u8; 4],
    mortar: [u8; 4],
    jitter: f32,
    weathered: bool,
) -> [u8; 4] {
    let row = ly / 4;
    let in_y = ly % 4;
    let offset = if row % 2 == 1 { 4 } else { 0 };
    let in_x = (lx + offset) % 8;
    if in_y == 3 || in_x == 7 {
        return shade(mortar, 0.72 + jitter * 0.5);
    }
    if weathered && (lx + ly * 3).is_multiple_of(13) {
        return shade(mortar, 0.62);
    }
    let bevel = if in_y == 0 || in_x == 0 {
        1.14
    } else if in_y == 2 || in_x == 6 {
        0.84
    } else {
        1.0
    };
    let brick_var = if ((lx + offset) / 8 + row).is_multiple_of(2) {
        0.96
    } else {
        1.05
    };
    shade(brick, bevel * brick_var + jitter)
}

fn dungeon_wall_px(
    lx: u32,
    ly: u32,
    stone: [u8; 4],
    mortar: [u8; 4],
    jitter: f32,
    cracked: bool,
) -> [u8; 4] {
    let row = ly / 8;
    let in_y = ly % 8;
    let offset = if row == 1 { 8 } else { 0 };
    let in_x = (lx + offset) % 16;
    if in_y == 0 || in_y == 7 || in_x == 0 || in_x == 15 {
        return shade(mortar, 0.68 + jitter * 0.4);
    }
    if cracked && ((lx == 5 && (2..=6).contains(&ly)) || (lx == 6 && (5..=9).contains(&ly))) {
        return shade(mortar, 0.50);
    }
    let bevel = if in_y == 1 || in_x == 1 {
        1.18
    } else if in_y == 6 || in_x == 14 {
        0.80
    } else {
        1.0
    };
    shade(stone, bevel + jitter * 0.9)
}

fn grass_wall_px(
    lx: u32,
    ly: u32,
    grass: [u8; 4],
    dirt: [u8; 4],
    jitter: f32,
    rocky: bool,
) -> [u8; 4] {
    let overhang = 4 + ((lx * 3 + 1) % 3);
    if ly < overhang {
        let f = if ly == 0 {
            1.18
        } else if ly == overhang - 1 {
            0.78
        } else {
            1.0
        };
        return shade(grass, f + jitter);
    }
    if rocky && ((lx % 5 == 2 && ly % 5 == 1) || (lx % 6 == 4 && ly % 6 == 3)) {
        return shade([130, 136, 146, 255], 0.95 + jitter);
    }
    let pebble = if (lx + ly * 7).is_multiple_of(11) {
        0.80
    } else {
        1.0
    };
    shade(dirt, pebble + jitter)
}

fn grass_floor_px(
    lx: u32,
    ly: u32,
    grass: [u8; 4],
    flower: [u8; 4],
    jitter: f32,
    flowers: bool,
) -> [u8; 4] {
    if flowers && ((lx == 4 && ly == 5) || (lx == 11 && ly == 10) || (lx == 12 && ly == 4)) {
        return flower;
    }
    let blade = if (lx * 5 + ly * 3).is_multiple_of(9) {
        1.14
    } else if (lx + ly * 5).is_multiple_of(13) {
        0.86
    } else {
        1.0
    };
    shade(grass, blade + jitter * 0.8)
}

fn floor_stone_px(lx: u32, ly: u32, base: [u8; 4], alt: [u8; 4], jitter: f32) -> [u8; 4] {
    if lx == 0 || ly == 0 {
        return shade(base, 0.76 + jitter * 0.4);
    }
    if (lx == 8 && ly < 8) || (ly == 8) {
        return shade(base, 0.82 + jitter * 0.4);
    }
    let mix = if ((lx / 8) + (ly / 8)).is_multiple_of(2) {
        0.20
    } else {
        0.08
    };
    shade(lerp_rgba(base, alt, mix), 1.0 + jitter * 0.6)
}

fn platform_px(
    lx: u32,
    ly: u32,
    top: [u8; 4],
    body: [u8; 4],
    rivet: [u8; 4],
    jitter: f32,
) -> [u8; 4] {
    if ly < 2 {
        return shade(top, 1.16 + jitter * 0.5);
    }
    if ly < 6 {
        if (lx == 2 || lx == 13) && ly == 4 {
            return rivet;
        }
        return shade(top, 0.92 + jitter * 0.7);
    }
    if ly < 9 {
        return shade(body, 0.78 + jitter * 0.5);
    }
    // Slight shadow trim below platform deck so floating ledges read crisply.
    if ly < 11 && (lx.is_multiple_of(4) || lx % 4 == 1) {
        return shade(body, 0.55);
    }
    [0, 0, 0, 0]
}

fn grass_platform_px(lx: u32, ly: u32, grass: [u8; 4], dirt: [u8; 4], jitter: f32) -> [u8; 4] {
    let tuft = 4 + (lx % 2);
    if ly < tuft {
        return shade(grass, if ly == 0 { 1.18 } else { 0.96 } + jitter);
    }
    if ly < 10 {
        let edge = if ly == 9 || lx == 0 || lx == 15 {
            0.76
        } else {
            1.0
        };
        return shade(dirt, edge + jitter);
    }
    [0, 0, 0, 0]
}

fn emblem_px(
    lx: u32,
    ly: u32,
    primary: [u8; 4],
    secondary: [u8; 4],
    accent: [u8; 4],
    jitter: f32,
) -> [u8; 4] {
    let dx = (lx as i32 - 7).abs();
    let dy = (ly as i32 - 7).abs();
    let manhattan = dx + dy;
    if lx == 0 || lx == 15 || ly == 0 || ly == 15 {
        return shade(secondary, 0.65);
    }
    if lx == 1 || lx == 14 || ly == 1 || ly == 14 {
        return shade(primary, 0.90 + jitter * 0.4);
    }
    if manhattan <= 2 {
        return shade(accent, 1.18);
    }
    if manhattan <= 4 {
        return shade(accent, 0.92 + jitter * 0.3);
    }
    if manhattan == 5 {
        return shade(secondary, 0.58);
    }
    shade(secondary, 0.85 + jitter * 0.6)
}

fn grate_or_moss_floor_px(
    lx: u32,
    ly: u32,
    base: [u8; 4],
    accent: [u8; 4],
    jitter: f32,
) -> [u8; 4] {
    if lx == 0 || lx == 15 || ly == 0 || ly == 15 {
        return shade(base, 0.70);
    }
    if lx.is_multiple_of(4) || ly.is_multiple_of(4) {
        return shade(base, 0.98 + jitter * 0.4);
    }
    if (lx + ly).is_multiple_of(7) {
        return lerp_rgba(base, accent, 0.25);
    }
    shade(base, 0.50 + jitter * 0.4)
}

fn trim_block_px(
    lx: u32,
    ly: u32,
    primary: [u8; 4],
    secondary: [u8; 4],
    accent: [u8; 4],
    jitter: f32,
) -> [u8; 4] {
    if lx == 0 || lx == 15 || ly == 0 || ly == 15 {
        return shade(secondary, 0.68);
    }
    if ly == 2 || ly == 13 {
        return shade(accent, 0.88 + jitter * 0.3);
    }
    if lx % 4 == 1 {
        return shade(primary, 1.12 + jitter * 0.5);
    }
    if lx % 4 == 3 {
        return shade(primary, 0.80 + jitter * 0.5);
    }
    shade(primary, 0.96 + jitter * 0.6)
}

fn alcove_px(
    lx: u32,
    ly: u32,
    primary: [u8; 4],
    secondary: [u8; 4],
    accent: [u8; 4],
    jitter: f32,
) -> [u8; 4] {
    let dx = lx as i32 - 8;
    let dy = ly as i32 - 7;
    let in_arch = ((3..=12).contains(&lx) && ly >= 6) || (dx * dx + dy * dy <= 20 && ly < 7);
    if in_arch {
        if lx == 8 && ly == 8 {
            return shade(accent, 0.95);
        }
        return shade(secondary, 0.40 + jitter * 0.2);
    }
    shade(primary, 0.88 + jitter * 0.6)
}

fn render_checker(
    width: u32,
    height: u32,
    primary: [u8; 4],
    secondary: [u8; 4],
    accent: [u8; 4],
    rng: &mut ChaCha8Rng,
) -> RgbaImage {
    let mut img = RgbaImage::new(width, height);
    let cell = (width.min(height) / 8).max(1);
    for y in 0..height {
        for x in 0..width {
            let cx = x / cell;
            let cy = y / cell;
            let is_a = (cx + cy).is_multiple_of(2);
            let grain = (rng_f32(rng) - 0.5) * 0.06;
            let border = x % cell == 0 || y % cell == 0;
            let base = if is_a { primary } else { secondary };
            let px = if border && cell >= 8 {
                lerp_rgba(base, accent, 0.14)
            } else {
                shade(base, 1.0 + grain)
            };
            img.put_pixel(x, y, Rgba(px));
        }
    }
    img
}

#[derive(Clone, Copy)]
enum SpriteKind {
    Hero,
    Key,
    Door,
    Flag,
}

fn render_sprite(
    width: u32,
    height: u32,
    kind: SpriteKind,
    primary: [u8; 4],
    secondary: [u8; 4],
    accent: [u8; 4],
    rng: &mut ChaCha8Rng,
) -> RgbaImage {
    // Pattern characters: '.' transparent, 'O' dark outline, 'P' primary, 'S' secondary,
    // 'A' accent, 'H' highlight, 'E' eye/skin.
    let pattern: [&str; 16] = match kind {
        SpriteKind::Hero => [
            "................",
            ".....OOOOOO.....",
            "....OPPPPPPO....",
            "...OPPHHPPPPO...",
            "...OEEEEEEEEO...",
            "...OEHOEEHOEO...",
            "....OEEEEEEO....",
            "...OOAAAPAAOO...",
            "..OPPPPPPPPPPO..",
            "..OPSPPPPPPSPO..",
            "..OOPPPAAAPPOO..",
            "...OPPPPPPPPO...",
            "...OSSSOOSSSO...",
            "...OSSSOOSSSO...",
            "...OOSOO.OOSO...",
            "................",
        ],
        SpriteKind::Key => [
            "................",
            ".....OOOOOO.....",
            "....OPHHHHPO....",
            "...OPHAAAAPPO...",
            "...OPO....OPO...",
            "...OPO....OPO...",
            "...OPAAAAAPPO...",
            "....OPPPPPPO....",
            ".....OOHHOO.....",
            "......OHPOOOOO..",
            "......OHPAAHPO..",
            "......OHPOOOOO..",
            "......OHPOOO....",
            "......OHPAPO....",
            "......OHPOOO....",
            ".......OO.......",
        ],
        SpriteKind::Door => [
            "....OOOOOOOO....",
            "..OOSPPPPPPSSO..",
            ".OSSPPHHHHHPSSO.",
            ".OSSPPPSPPPOSSO.",
            ".OSPPPPPPPPPPPO.",
            ".OSPPPPPPPPPPPO.",
            ".OSAAAPPPPPPAAO.",
            ".OSPPPPPPPPPPPO.",
            ".OSPPPPPPAAAPPO.",
            ".OSPPPPPPAAAPPO.",
            ".OSPPPPPPPPPPPO.",
            ".OSAAAPPPPPPAAO.",
            ".OSPPPPPPPPPPPO.",
            ".OSPPPPPPPPPPPO.",
            ".OSSPPPPPPPPSSO.",
            ".OOOOOOOOOOOOOO.",
        ],
        SpriteKind::Flag => [
            "....OO..........",
            "...OSSO.OOOOOO..",
            "...OSSOPPPPPPO..",
            "...OSSOPPHHPAAO.",
            "...OSSOPPPPPPPPO",
            "...OSSOPPPAAPPO.",
            "...OSSOPPPPPPO..",
            "...OSSOOOOOOO...",
            "...OSSO.........",
            "...OSSO.........",
            "...OSSO.........",
            "...OSSO.........",
            "...OSSO.........",
            "..OSSSSO........",
            ".OSSSSSSO.......",
            ".OOOOOOOO.......",
        ],
    };

    let outline = [18, 22, 30, 255];
    let skin = [242, 200, 162, 255];
    let highlight = lerp_rgba(primary, [255, 255, 255, 255], 0.45);
    let mut base = RgbaImage::new(16, 16);
    for (y, row) in pattern.iter().enumerate() {
        for (x, ch) in row.chars().enumerate() {
            let jitter = (rng_f32(rng) - 0.5) * 0.06;
            let px = match ch {
                '.' => [0, 0, 0, 0],
                'O' => outline,
                'P' => shade(primary, 1.0 + jitter),
                'S' => shade(secondary, 1.0 + jitter),
                'A' => shade(accent, 1.0 + jitter),
                'H' => shade(highlight, 1.0 + jitter * 0.5),
                'E' => skin,
                _ => [0, 0, 0, 0],
            };
            base.put_pixel(x as u32, y as u32, Rgba(px));
        }
    }
    scale_nearest(&base, width, height)
}

fn render_noise(
    width: u32,
    height: u32,
    primary: [u8; 4],
    secondary: [u8; 4],
    accent: [u8; 4],
    rng: &mut ChaCha8Rng,
) -> RgbaImage {
    // Seeded 3-octave tileable value noise (smooth bilinear interpolation).
    let g1 = make_noise_grid(8, rng);
    let g2 = make_noise_grid(16, rng);
    let g3 = make_noise_grid(32, rng);

    let mut img = RgbaImage::new(width, height);
    for y in 0..height {
        let v = (y as f32) / (height.max(1) as f32);
        for x in 0..width {
            let u = (x as f32) / (width.max(1) as f32);
            let n = sample_grid(&g1, 8, u, v) * 0.55
                + sample_grid(&g2, 16, u, v) * 0.30
                + sample_grid(&g3, 32, u, v) * 0.15;
            let px = if n < 0.5 {
                lerp_rgba(secondary, primary, n * 2.0)
            } else {
                lerp_rgba(primary, accent, (n - 0.5) * 2.0)
            };
            img.put_pixel(x, y, Rgba(px));
        }
    }
    img
}

fn make_noise_grid(size: usize, rng: &mut ChaCha8Rng) -> Vec<f32> {
    (0..size * size).map(|_| rng_f32(rng)).collect()
}

fn sample_grid(grid: &[f32], size: usize, u: f32, v: f32) -> f32 {
    let x = u * (size as f32);
    let y = v * (size as f32);
    let x0 = (x.floor() as usize) % size;
    let y0 = (y.floor() as usize) % size;
    let x1 = (x0 + 1) % size;
    let y1 = (y0 + 1) % size;
    let fx = x.fract();
    let fy = y.fract();
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let c00 = grid[y0 * size + x0];
    let c10 = grid[y0 * size + x1];
    let c01 = grid[y1 * size + x0];
    let c11 = grid[y1 * size + x1];
    let top = c00 + (c10 - c00) * sx;
    let bot = c01 + (c11 - c01) * sx;
    top + (bot - top) * sy
}

fn scale_nearest(src: &RgbaImage, width: u32, height: u32) -> RgbaImage {
    let sw = src.width();
    let sh = src.height();
    if sw == width && sh == height {
        return src.clone();
    }
    let mut dst = RgbaImage::new(width, height);
    for y in 0..height {
        let sy = ((y as u64) * (sh as u64) / (height.max(1) as u64)) as u32;
        for x in 0..width {
            let sx = ((x as u64) * (sw as u64) / (width.max(1) as u64)) as u32;
            dst.put_pixel(x, y, *src.get_pixel(sx.min(sw - 1), sy.min(sh - 1)));
        }
    }
    dst
}
