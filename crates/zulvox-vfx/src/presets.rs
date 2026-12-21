//! Built-in particle emitter presets, color parsing, and preset resolution.

use zulvox_contract::VfxEmitterComponent;

/// Canonical list of built-in VFX emitter preset names.
pub const PRESETS: &[&str] = &["sparks", "smoke", "fire", "magic", "snow", "dust", "burst"];

// Contract defaults mirrored from `zulvox-contract/src/components.rs` so
// `resolve_emitter` can apply preset values while preserving explicit overrides.
const DEFAULT_RATE: f32 = 12.0;
const DEFAULT_BURST: u32 = 0;
const DEFAULT_LIFETIME_S: [f32; 2] = [0.5, 1.2];
const DEFAULT_SPEED: [f32; 2] = [0.8, 2.2];
const DEFAULT_SIZE: [f32; 2] = [0.18, 0.04];
const DEFAULT_GRAVITY: f32 = -2.0;
const DEFAULT_SPREAD_DEG: f32 = 35.0;
const DEFAULT_COLOR_START: &str = "#fde047";
const DEFAULT_COLOR_END: &str = "#f9731600";
const DEFAULT_MAX_PARTICLES: u32 = 128;
const DEFAULT_LOOPED: bool = true;
const DEFAULT_PLAYING: bool = true;

/// Returns the canonical slice of built-in VFX preset names.
pub fn list_presets() -> &'static [&'static str] {
    PRESETS
}

/// Builds a tuned [`VfxEmitterComponent`] for a named built-in preset.
///
/// Lookup is case-insensitive and ignores surrounding whitespace. Returns `None`
/// if `name` is not a recognized preset.
pub fn preset_emitter(name: &str, seed: u64) -> Option<VfxEmitterComponent> {
    let key = name.trim().to_ascii_lowercase();
    let emitter = match key.as_str() {
        "sparks" => VfxEmitterComponent {
            preset: Some("sparks".to_string()),
            rate: 32.0,
            burst: 0,
            lifetime_s: [0.25, 0.70],
            speed: [2.8, 5.5],
            size: [0.10, 0.02],
            gravity: -9.0,
            spread_deg: 42.0,
            color_start: "#fff3a1".to_string(),
            color_end: "#f9731600".to_string(),
            max_particles: 192,
            looped: true,
            playing: true,
            seed,
        },
        "smoke" => VfxEmitterComponent {
            preset: Some("smoke".to_string()),
            rate: 10.0,
            burst: 0,
            lifetime_s: [1.6, 3.2],
            speed: [0.35, 0.95],
            size: [0.28, 1.15],
            gravity: 0.9,
            spread_deg: 28.0,
            color_start: "#64748b88".to_string(),
            color_end: "#cbd5e100".to_string(),
            max_particles: 128,
            looped: true,
            playing: true,
            seed,
        },
        "fire" => VfxEmitterComponent {
            preset: Some("fire".to_string()),
            rate: 36.0,
            burst: 0,
            lifetime_s: [0.35, 0.85],
            speed: [0.9, 2.2],
            size: [0.32, 0.06],
            gravity: 2.2,
            spread_deg: 20.0,
            color_start: "#fef08a".to_string(),
            color_end: "#dc262600".to_string(),
            max_particles: 192,
            looped: true,
            playing: true,
            seed,
        },
        "magic" => VfxEmitterComponent {
            preset: Some("magic".to_string()),
            rate: 24.0,
            burst: 0,
            lifetime_s: [0.8, 1.7],
            speed: [0.6, 1.8],
            size: [0.16, 0.03],
            gravity: 0.35,
            spread_deg: 110.0,
            color_start: "#67e8f9".to_string(),
            color_end: "#a855f700".to_string(),
            max_particles: 160,
            looped: true,
            playing: true,
            seed,
        },
        "snow" => VfxEmitterComponent {
            preset: Some("snow".to_string()),
            rate: 28.0,
            burst: 0,
            lifetime_s: [2.8, 5.2],
            speed: [0.2, 0.7],
            size: [0.10, 0.08],
            gravity: -0.75,
            spread_deg: 180.0,
            color_start: "#f8fafce6".to_string(),
            color_end: "#e0f2fe00".to_string(),
            max_particles: 256,
            looped: true,
            playing: true,
            seed,
        },
        "dust" => VfxEmitterComponent {
            preset: Some("dust".to_string()),
            rate: 14.0,
            burst: 0,
            lifetime_s: [1.8, 3.6],
            speed: [0.12, 0.45],
            size: [0.08, 0.16],
            gravity: -0.15,
            spread_deg: 160.0,
            color_start: "#d6c7a966".to_string(),
            color_end: "#a89f9100".to_string(),
            max_particles: 128,
            looped: true,
            playing: true,
            seed,
        },
        "burst" => VfxEmitterComponent {
            preset: Some("burst".to_string()),
            rate: 0.0,
            burst: 32,
            lifetime_s: [0.3, 0.75],
            speed: [2.5, 6.5],
            size: [0.22, 0.02],
            gravity: -5.5,
            spread_deg: 180.0,
            color_start: "#fef9c3".to_string(),
            color_end: "#fb718500".to_string(),
            max_particles: 256,
            looped: false,
            playing: true,
            seed,
        },
        _ => return None,
    };
    Some(emitter)
}

/// Resolves an emitter component against its named preset (if known).
///
/// Because [`VfxEmitterComponent`] stores concrete contract-defaulted fields
/// instead of `Option<T>`, any field in `comp` that equals the contract default
/// inherits the preset's tuned value, while any field differing from the
/// contract default is preserved as an explicit override.
///
/// If `comp.preset` is `None` or names an unknown preset, `comp` is returned
/// unchanged.
pub fn resolve_emitter(comp: &VfxEmitterComponent) -> VfxEmitterComponent {
    let Some(name) = comp.preset.as_deref() else {
        return comp.clone();
    };
    let Some(mut resolved) = preset_emitter(name, comp.seed) else {
        return comp.clone();
    };

    if comp.rate != DEFAULT_RATE {
        resolved.rate = comp.rate;
    }
    if comp.burst != DEFAULT_BURST {
        resolved.burst = comp.burst;
    }
    if comp.lifetime_s != DEFAULT_LIFETIME_S {
        resolved.lifetime_s = comp.lifetime_s;
    }
    if comp.speed != DEFAULT_SPEED {
        resolved.speed = comp.speed;
    }
    if comp.size != DEFAULT_SIZE {
        resolved.size = comp.size;
    }
    if comp.gravity != DEFAULT_GRAVITY {
        resolved.gravity = comp.gravity;
    }
    if comp.spread_deg != DEFAULT_SPREAD_DEG {
        resolved.spread_deg = comp.spread_deg;
    }
    if comp.color_start != DEFAULT_COLOR_START {
        resolved.color_start = comp.color_start.clone();
    }
    if comp.color_end != DEFAULT_COLOR_END {
        resolved.color_end = comp.color_end.clone();
    }
    if comp.max_particles != DEFAULT_MAX_PARTICLES {
        resolved.max_particles = comp.max_particles;
    }
    if comp.looped != DEFAULT_LOOPED {
        resolved.looped = comp.looped;
    }
    if comp.playing != DEFAULT_PLAYING {
        resolved.playing = comp.playing;
    }
    resolved.seed = comp.seed;
    resolved
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Parses `#RGB`, `#RRGGBB`, or `#RRGGBBAA` hex colors into linear RGBA floats.
///
/// RGB channels are converted from sRGB to linear space using the standard
/// IEC 61966-2-1 transfer function; alpha remains linear. Leading/trailing
/// whitespace and an optional `#` prefix are accepted. Malformed strings fall
/// back to opaque white `[1.0, 1.0, 1.0, 1.0]`.
pub fn parse_hex_rgba_linear(hex: &str) -> [f32; 4] {
    let s = hex.trim().trim_start_matches('#');
    let parse_pair = |i: usize| -> Option<f32> {
        u8::from_str_radix(s.get(i..i + 2)?, 16)
            .ok()
            .map(|v| (v as f32) / 255.0)
    };
    let expand_nibble = |i: usize| -> Option<f32> {
        let d = u8::from_str_radix(s.get(i..i + 1)?, 16).ok()?;
        Some(((d * 17) as f32) / 255.0)
    };

    let parsed = match s.len() {
        3 => (|| Some((expand_nibble(0)?, expand_nibble(1)?, expand_nibble(2)?, 1.0)))(),
        6 => (|| Some((parse_pair(0)?, parse_pair(2)?, parse_pair(4)?, 1.0)))(),
        8 => (|| {
            Some((
                parse_pair(0)?,
                parse_pair(2)?,
                parse_pair(4)?,
                parse_pair(6)?,
            ))
        })(),
        _ => None,
    };

    let (r, g, b, a) = parsed.unwrap_or((1.0, 1.0, 1.0, 1.0));
    [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a]
}
