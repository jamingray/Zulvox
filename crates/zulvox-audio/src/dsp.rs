//! Pure-Rust stereo audio DSP chain: RBJ biquad filters, Schroeder/comb-allpass reverb presets,
//! and sidechain bus ducking (`v2.5.0`, strictly outside `StateDigest`).

use std::f32::consts::PI;

use zulvox_contract::{AudioBus, ReverbPreset};

/// Per-bus DSP configuration applied after summing voices onto that bus.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BusDspConfig {
    pub low_pass_hz: Option<f32>,
    pub high_pass_hz: Option<f32>,
    pub reverb_preset: ReverbPreset,
    pub reverb_wet: f32,
}

/// Sidechain bus ducking configuration (e.g. `ui`/`sfx` activity attenuating `music`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SidechainDuckConfig {
    pub source_bus: AudioBus,
    pub target_bus: AudioBus,
    pub duck_gain: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub threshold: f32,
}

impl Default for SidechainDuckConfig {
    fn default() -> Self {
        Self {
            source_bus: AudioBus::Sfx,
            target_bus: AudioBus::Music,
            duck_gain: 0.35,
            attack_ms: 15.0,
            release_ms: 250.0,
            threshold: 0.05,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl BiquadCoeffs {
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }

    fn low_pass(cutoff_hz: f32, sample_rate: f32) -> Self {
        let fc = cutoff_hz.clamp(20.0, (sample_rate * 0.45).max(21.0));
        let omega = 2.0 * PI * fc / sample_rate.max(1.0);
        let sin_w = omega.sin();
        let cos_w = omega.cos();
        let q = std::f32::consts::FRAC_1_SQRT_2;
        let alpha = sin_w / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b1 = 1.0 - cos_w;
        Self {
            b0: (b1 * 0.5) / a0,
            b1: b1 / a0,
            b2: (b1 * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn high_pass(cutoff_hz: f32, sample_rate: f32) -> Self {
        let fc = cutoff_hz.clamp(20.0, (sample_rate * 0.45).max(21.0));
        let omega = 2.0 * PI * fc / sample_rate.max(1.0);
        let sin_w = omega.sin();
        let cos_w = omega.cos();
        let q = std::f32::consts::FRAC_1_SQRT_2;
        let alpha = sin_w / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b = 1.0 + cos_w;
        Self {
            b0: (b * 0.5) / a0,
            b1: (-b) / a0,
            b2: (b * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }
}

/// Stereo biquad filter (RBJ EQ Cookbook, Direct Form II transposed).
#[derive(Debug, Clone)]
pub struct StereoBiquad {
    coeffs: BiquadCoeffs,
    s1_l: f32,
    s2_l: f32,
    s1_r: f32,
    s2_r: f32,
}

impl Default for StereoBiquad {
    fn default() -> Self {
        Self {
            coeffs: BiquadCoeffs::identity(),
            s1_l: 0.0,
            s2_l: 0.0,
            s1_r: 0.0,
            s2_r: 0.0,
        }
    }
}

impl StereoBiquad {
    pub fn set_low_pass(&mut self, cutoff_hz: Option<f32>, sample_rate: u32) {
        self.coeffs = match cutoff_hz.filter(|f| f.is_finite()) {
            Some(fc) => BiquadCoeffs::low_pass(fc, sample_rate as f32),
            None => BiquadCoeffs::identity(),
        };
    }

    pub fn set_high_pass(&mut self, cutoff_hz: Option<f32>, sample_rate: u32) {
        self.coeffs = match cutoff_hz.filter(|f| f.is_finite()) {
            Some(fc) => BiquadCoeffs::high_pass(fc, sample_rate as f32),
            None => BiquadCoeffs::identity(),
        };
    }

    #[inline]
    pub fn process_pair(&mut self, l: f32, r: f32) -> (f32, f32) {
        let c = self.coeffs;
        let out_l = c.b0 * l + self.s1_l;
        self.s1_l = c.b1 * l - c.a1 * out_l + self.s2_l;
        self.s2_l = c.b2 * l - c.a2 * out_l;

        let out_r = c.b0 * r + self.s1_r;
        self.s1_r = c.b1 * r - c.a1 * out_r + self.s2_r;
        self.s2_r = c.b2 * r - c.a2 * out_r;
        (out_l, out_r)
    }
}

#[derive(Debug, Clone)]
struct Comb {
    buf: Vec<f32>,
    idx: usize,
    filter_store: f32,
}

impl Comb {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(8)],
            idx: 0,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let output = self.buf[self.idx];
        self.filter_store = output * (1.0 - damp) + self.filter_store * damp;
        self.buf[self.idx] = input + self.filter_store * feedback;
        self.idx = (self.idx + 1) % self.buf.len();
        output
    }
}

#[derive(Debug, Clone)]
struct Allpass {
    buf: Vec<f32>,
    idx: usize,
}

impl Allpass {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(8)],
            idx: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buffered = self.buf[self.idx];
        let output = -input + buffered;
        self.buf[self.idx] = input + buffered * 0.5;
        self.idx = (self.idx + 1) % self.buf.len();
        output
    }
}

/// Pure-Rust 4-comb + 2-allpass Schroeder stereo reverb with preset room profiles.
#[derive(Debug, Clone)]
pub struct StereoReverb {
    combs_l: [Comb; 4],
    combs_r: [Comb; 4],
    allpass_l: [Allpass; 2],
    allpass_r: [Allpass; 2],
    preset: ReverbPreset,
    feedback: f32,
    damp: f32,
    wet: f32,
}

impl StereoReverb {
    pub fn new(sample_rate: u32) -> Self {
        let sr_scale = (sample_rate as f32 / 48_000.0).max(0.25);
        let scaled = |n: usize| ((n as f32) * sr_scale).round().max(16.0) as usize;
        let spread = 23;
        let mut rv = Self {
            combs_l: [
                Comb::new(scaled(1116)),
                Comb::new(scaled(1188)),
                Comb::new(scaled(1277)),
                Comb::new(scaled(1356)),
            ],
            combs_r: [
                Comb::new(scaled(1116 + spread)),
                Comb::new(scaled(1188 + spread)),
                Comb::new(scaled(1277 + spread)),
                Comb::new(scaled(1356 + spread)),
            ],
            allpass_l: [Allpass::new(scaled(556)), Allpass::new(scaled(441))],
            allpass_r: [
                Allpass::new(scaled(556 + spread)),
                Allpass::new(scaled(441 + spread)),
            ],
            preset: ReverbPreset::Off,
            feedback: 0.0,
            damp: 0.5,
            wet: 0.0,
        };
        rv.configure(ReverbPreset::Off, 0.0);
        rv
    }

    pub fn configure(&mut self, preset: ReverbPreset, wet: f32) {
        self.preset = preset;
        let (fb, damp) = match preset {
            ReverbPreset::Off => (0.0, 0.5),
            ReverbPreset::Room => (0.62, 0.45),
            ReverbPreset::Hall => (0.78, 0.32),
            ReverbPreset::Cavern => (0.85, 0.25),
            ReverbPreset::Sanctum => (0.88, 0.18),
            ReverbPreset::Cathedral => (0.91, 0.14),
        };
        self.feedback = fb;
        self.damp = damp;
        self.wet = if preset == ReverbPreset::Off || !wet.is_finite() {
            0.0
        } else {
            wet.clamp(0.0, 1.0)
        };
    }

    #[inline]
    pub fn process_pair(&mut self, l: f32, r: f32) -> (f32, f32) {
        if self.wet <= 1e-4 {
            return (l, r);
        }
        let mono_in = (l + r) * 0.125;
        let mut out_l = 0.0_f32;
        let mut out_r = 0.0_f32;
        for c in &mut self.combs_l {
            out_l += c.process(mono_in, self.feedback, self.damp);
        }
        for c in &mut self.combs_r {
            out_r += c.process(mono_in, self.feedback, self.damp);
        }
        for ap in &mut self.allpass_l {
            out_l = ap.process(out_l);
        }
        for ap in &mut self.allpass_r {
            out_r = ap.process(out_r);
        }
        let dry = 1.0 - self.wet * 0.45;
        (l * dry + out_l * self.wet, r * dry + out_r * self.wet)
    }
}

/// Complete per-bus DSP state held inside [`crate::AudioEngine`].
#[derive(Debug, Clone)]
pub struct BusDspState {
    pub config: BusDspConfig,
    pub lp: StereoBiquad,
    pub hp: StereoBiquad,
    pub reverb: StereoReverb,
}

impl BusDspState {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            config: BusDspConfig::default(),
            lp: StereoBiquad::default(),
            hp: StereoBiquad::default(),
            reverb: StereoReverb::new(sample_rate),
        }
    }

    pub fn apply(&mut self, cfg: BusDspConfig, sample_rate: u32) {
        self.config = cfg;
        self.lp.set_low_pass(cfg.low_pass_hz, sample_rate);
        self.hp.set_high_pass(cfg.high_pass_hz, sample_rate);
        self.reverb.configure(cfg.reverb_preset, cfg.reverb_wet);
    }

    #[inline]
    pub fn process_buffer(&mut self, buf: &mut [f32]) {
        if self.config.low_pass_hz.is_none()
            && self.config.high_pass_hz.is_none()
            && (self.config.reverb_preset == ReverbPreset::Off || self.config.reverb_wet <= 1e-4)
        {
            return;
        }
        let frames = buf.len() / 2;
        for f in 0..frames {
            let (mut l, mut r) = (buf[f * 2], buf[f * 2 + 1]);
            if self.config.high_pass_hz.is_some() {
                (l, r) = self.hp.process_pair(l, r);
            }
            if self.config.low_pass_hz.is_some() {
                (l, r) = self.lp.process_pair(l, r);
            }
            (l, r) = self.reverb.process_pair(l, r);
            buf[f * 2] = l;
            buf[f * 2 + 1] = r;
        }
    }
}

/// Runtime envelope follower driving sidechain bus ducking.
#[derive(Debug, Clone)]
pub struct SidechainState {
    pub config: SidechainDuckConfig,
    pub env: f32,
}

impl SidechainState {
    pub fn new(config: SidechainDuckConfig) -> Self {
        Self { config, env: 0.0 }
    }

    /// Computes smoothed duck gain multiplier in `[duck_gain, 1.0]` from `source_buf` peak.
    pub fn update_gain(&mut self, source_buf: &[f32], frames: usize, sample_rate: u32) -> f32 {
        let mut peak = 0.0_f32;
        for &s in source_buf {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
        let dt_ms = (frames as f32 / sample_rate.max(1) as f32) * 1000.0;
        let target = if peak >= self.config.threshold {
            1.0
        } else {
            0.0
        };
        let tau = if target > self.env {
            self.config.attack_ms.max(1.0)
        } else {
            self.config.release_ms.max(1.0)
        };
        let alpha = (1.0 - (-dt_ms / tau).exp()).clamp(0.0, 1.0);
        self.env += (target - self.env) * alpha;
        let duck = self.config.duck_gain.clamp(0.0, 1.0);
        1.0 - self.env * (1.0 - duck)
    }
}
