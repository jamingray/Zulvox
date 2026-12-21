use std::f32::consts::TAU as TAU_F32;
use std::f64::consts::TAU as TAU_F64;
use std::path::Path;

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::AudioError;
use crate::mixer::SAMPLE_RATE;
use crate::wav::{AudioClip, encode_wav_pcm16};

const PRESETS: &[&str] = &[
    "pickup",
    "unlock",
    "jump",
    "goal",
    "hit",
    "laser",
    "click",
    "footstep",
    "ambient-hum",
];

/// Basic oscillator waveform used by [`synthesize`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Waveform {
    #[default]
    Sine,
    Square,
    Triangle,
    Saw,
    Noise,
}

/// Parameters for deterministic ChaCha8-seeded procedural sound synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SynthSpec {
    pub waveform: Waveform,
    pub freq_hz: f32,
    pub freq_end_hz: Option<f32>,
    pub duration_s: f32,
    pub attack_s: f32,
    pub decay_s: f32,
    pub sustain: f32,
    pub release_s: f32,
    pub gain: f32,
    pub lowpass_hz: Option<f32>,
    pub notes_hz: Option<Vec<f32>>,
    pub sample_rate: u32,
    pub seed: u64,
}

impl Default for SynthSpec {
    fn default() -> Self {
        Self {
            waveform: Waveform::Sine,
            freq_hz: 440.0,
            freq_end_hz: None,
            duration_s: 0.25,
            attack_s: 0.005,
            decay_s: 0.05,
            sustain: 0.6,
            release_s: 0.05,
            gain: 0.5,
            lowpass_hz: None,
            notes_hz: None,
            sample_rate: SAMPLE_RATE,
            seed: 1,
        }
    }
}

/// Summary report returned after writing a synthesized WAV file to disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SynthReport {
    pub path: String,
    pub sample_rate: u32,
    pub frames: usize,
    pub duration_s: f32,
    pub peak: f32,
    pub rms: f32,
    pub sha256: String,
    pub bytes: usize,
}

/// Lists all built-in procedural SFX preset names.
pub fn list_presets() -> &'static [&'static str] {
    PRESETS
}

/// Returns the deterministic [`SynthSpec`] for a named built-in preset.
pub fn preset_spec(name: &str, seed: u64) -> Option<SynthSpec> {
    let spec = match name {
        "pickup" => SynthSpec {
            waveform: Waveform::Triangle,
            freq_hz: 587.33,
            freq_end_hz: None,
            duration_s: 0.22,
            attack_s: 0.004,
            decay_s: 0.06,
            sustain: 0.45,
            release_s: 0.06,
            gain: 0.55,
            lowpass_hz: Some(6000.0),
            notes_hz: Some(vec![587.33, 880.0, 1174.66]),
            sample_rate: SAMPLE_RATE,
            seed,
        },
        "unlock" => SynthSpec {
            waveform: Waveform::Sine,
            freq_hz: 440.0,
            freq_end_hz: None,
            duration_s: 0.42,
            attack_s: 0.008,
            decay_s: 0.08,
            sustain: 0.55,
            release_s: 0.12,
            gain: 0.55,
            lowpass_hz: Some(4500.0),
            notes_hz: Some(vec![440.0, 554.37, 659.25, 880.0]),
            sample_rate: SAMPLE_RATE,
            seed,
        },
        "jump" => SynthSpec {
            waveform: Waveform::Sine,
            freq_hz: 190.0,
            freq_end_hz: Some(540.0),
            duration_s: 0.18,
            attack_s: 0.005,
            decay_s: 0.04,
            sustain: 0.5,
            release_s: 0.06,
            gain: 0.5,
            lowpass_hz: None,
            notes_hz: None,
            sample_rate: SAMPLE_RATE,
            seed,
        },
        "goal" => SynthSpec {
            waveform: Waveform::Triangle,
            freq_hz: 523.25,
            freq_end_hz: None,
            duration_s: 0.72,
            attack_s: 0.01,
            decay_s: 0.1,
            sustain: 0.65,
            release_s: 0.22,
            gain: 0.6,
            lowpass_hz: Some(5500.0),
            notes_hz: Some(vec![523.25, 659.25, 783.99, 1046.5]),
            sample_rate: SAMPLE_RATE,
            seed,
        },
        "hit" => SynthSpec {
            waveform: Waveform::Noise,
            freq_hz: 140.0,
            freq_end_hz: None,
            duration_s: 0.16,
            attack_s: 0.002,
            decay_s: 0.06,
            sustain: 0.15,
            release_s: 0.08,
            gain: 0.75,
            lowpass_hz: Some(700.0),
            notes_hz: None,
            sample_rate: SAMPLE_RATE,
            seed,
        },
        "laser" => SynthSpec {
            waveform: Waveform::Saw,
            freq_hz: 1320.0,
            freq_end_hz: Some(160.0),
            duration_s: 0.20,
            attack_s: 0.002,
            decay_s: 0.05,
            sustain: 0.35,
            release_s: 0.06,
            gain: 0.45,
            lowpass_hz: Some(3200.0),
            notes_hz: None,
            sample_rate: SAMPLE_RATE,
            seed,
        },
        "click" => SynthSpec {
            waveform: Waveform::Square,
            freq_hz: 1100.0,
            freq_end_hz: Some(620.0),
            duration_s: 0.045,
            attack_s: 0.001,
            decay_s: 0.018,
            sustain: 0.1,
            release_s: 0.02,
            gain: 0.4,
            lowpass_hz: Some(3600.0),
            notes_hz: None,
            sample_rate: SAMPLE_RATE,
            seed,
        },
        "footstep" => SynthSpec {
            waveform: Waveform::Noise,
            freq_hz: 120.0,
            freq_end_hz: None,
            duration_s: 0.10,
            attack_s: 0.003,
            decay_s: 0.04,
            sustain: 0.1,
            release_s: 0.05,
            gain: 0.45,
            lowpass_hz: Some(420.0),
            notes_hz: None,
            sample_rate: SAMPLE_RATE,
            seed,
        },
        "ambient-hum" => SynthSpec {
            waveform: Waveform::Sine,
            freq_hz: 110.0,
            freq_end_hz: Some(112.0),
            duration_s: 1.5,
            attack_s: 0.15,
            decay_s: 0.15,
            sustain: 0.75,
            release_s: 0.25,
            gain: 0.22,
            lowpass_hz: Some(320.0),
            notes_hz: None,
            sample_rate: SAMPLE_RATE,
            seed,
        },
        _ => return None,
    };
    Some(spec)
}

/// Synthesizes a deterministic mono [`AudioClip`] from `spec`, clamped to `[-1.0, 1.0]`.
pub fn synthesize(spec: &SynthSpec) -> AudioClip {
    let sample_rate = spec.sample_rate.max(1);
    let duration_s = sanitize_non_neg(spec.duration_s);
    let total_frames = (duration_s * sample_rate as f32).round().max(0.0) as usize;
    if total_frames == 0 {
        return AudioClip {
            sample_rate,
            channels: 1,
            samples: Vec::new(),
        };
    }

    let actual_dur = total_frames as f32 / sample_rate as f32;
    let mut attack = sanitize_non_neg(spec.attack_s);
    let mut decay = sanitize_non_neg(spec.decay_s);
    let mut release = sanitize_non_neg(spec.release_s);
    let sustain = sanitize_unit(spec.sustain);
    let env_sum = attack + decay + release;
    if env_sum > actual_dur && env_sum > 0.0 {
        let scale = actual_dur / env_sum;
        attack *= scale;
        decay *= scale;
        release *= scale;
    }

    let gain = sanitize_non_neg(spec.gain);
    let lp_alpha = spec.lowpass_hz.and_then(|cutoff| {
        if cutoff.is_finite() && cutoff > 0.0 {
            let dt = 1.0 / sample_rate as f32;
            let rc = 1.0 / (TAU_F32 * cutoff);
            Some((dt / (rc + dt)).clamp(0.0, 1.0))
        } else {
            None
        }
    });

    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);
    let mut phase = 0.0_f64;
    let mut lp_state = 0.0_f32;
    let mut samples = Vec::with_capacity(total_frames);

    for i in 0..total_frames {
        let t = i as f32 / sample_rate as f32;
        let u = if total_frames > 1 {
            i as f32 / (total_frames - 1) as f32
        } else {
            0.0
        };

        let freq = current_freq_hz(spec, u);
        phase = (phase + f64::from(freq) / f64::from(sample_rate)).rem_euclid(1.0);

        let osc = match spec.waveform {
            Waveform::Sine => (phase * TAU_F64).sin() as f32,
            Waveform::Square => {
                if phase < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            Waveform::Triangle => 1.0 - 4.0 * ((phase - 0.5).abs() as f32),
            Waveform::Saw => (2.0 * phase - 1.0) as f32,
            Waveform::Noise => {
                let r = (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
                r * 2.0 - 1.0
            }
        };

        let env = adsr_envelope(t, actual_dur, attack, decay, sustain, release);
        let mut s = osc * env * gain;
        if let Some(alpha) = lp_alpha {
            lp_state += alpha * (s - lp_state);
            s = lp_state;
        }
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        samples.push(clamped);
    }

    AudioClip {
        sample_rate,
        channels: 1,
        samples,
    }
}

/// Synthesizes `spec`, writes a PCM 16-bit WAV file to `out_path`, and returns its report and SHA-256.
pub fn synthesize_to_wav_file(
    spec: &SynthSpec,
    out_path: &Path,
) -> Result<SynthReport, AudioError> {
    if spec.sample_rate == 0 {
        return Err(AudioError::InvalidSpec("sampleRate must be >= 1".into()));
    }
    if !spec.duration_s.is_finite() || spec.duration_s <= 0.0 {
        return Err(AudioError::InvalidSpec("durationS must be > 0".into()));
    }

    let clip = synthesize(spec);
    let wav_bytes = encode_wav_pcm16(&clip);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, &wav_bytes)?;

    let sha256 = hex::encode(Sha256::digest(&wav_bytes));
    Ok(SynthReport {
        path: out_path.to_string_lossy().into_owned(),
        sample_rate: clip.sample_rate,
        frames: clip.samples.len(),
        duration_s: clip.duration_s(),
        peak: clip.peak(),
        rms: clip.rms(),
        sha256,
        bytes: wav_bytes.len(),
    })
}

fn current_freq_hz(spec: &SynthSpec, u: f32) -> f32 {
    if let Some(notes) = &spec.notes_hz
        && !notes.is_empty()
    {
        let idx = ((u * notes.len() as f32).floor() as usize).min(notes.len() - 1);
        return sanitize_non_neg(notes[idx]);
    }
    let start = sanitize_non_neg(spec.freq_hz);
    if let Some(end_raw) = spec.freq_end_hz {
        let end = sanitize_non_neg(end_raw);
        if start > 0.0 && end > 0.0 {
            return start * (end / start).powf(u);
        }
        return start + (end - start) * u;
    }
    start
}

fn adsr_envelope(t: f32, dur: f32, attack: f32, decay: f32, sustain: f32, release: f32) -> f32 {
    let release_start = (dur - release).max(0.0);
    if t < attack && attack > 0.0 {
        (t / attack).clamp(0.0, 1.0)
    } else if t < attack + decay && decay > 0.0 {
        let frac = ((t - attack) / decay).clamp(0.0, 1.0);
        1.0 - (1.0 - sustain) * frac
    } else if t < release_start {
        sustain
    } else if release > 0.0 {
        let frac = ((t - release_start) / release).clamp(0.0, 1.0);
        sustain * (1.0 - frac)
    } else {
        sustain
    }
}

fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
