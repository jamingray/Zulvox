use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use zulvox_contract::{AudioAttenuation, AudioBus};

use crate::wav::AudioClip;

/// Default stereo output sample rate used by [`AudioEngine`] and synth presets.
pub const SAMPLE_RATE: u32 = 48_000;

const MAX_RECENT_LABELS: usize = 16;
const DEFAULT_MAX_DISTANCE: f32 = 20.0;
const ALL_BUSES: [AudioBus; 5] = [
    AudioBus::Master,
    AudioBus::Music,
    AudioBus::Sfx,
    AudioBus::Ambient,
    AudioBus::Ui,
];

/// Spatial listener pose used to compute distance attenuation and equal-power stereo pan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Listener {
    pub position: [f32; 3],
    pub right: [f32; 3],
}

impl Default for Listener {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            right: [1.0, 0.0, 0.0],
        }
    }
}

/// Request to start playing an [`AudioClip`] on an [`AudioEngine`] or [`crate::AudioBackend`].
#[derive(Debug, Clone)]
pub struct PlayRequest {
    pub clip: Arc<AudioClip>,
    pub label: String,
    pub position: Option<[f32; 3]>,
    pub volume: f32,
    pub spatial: bool,
    pub looped: bool,
    pub max_distance: f32,
}

/// Bus routing and spatial attenuation options for [`AudioEngine::play_with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioPlayOptions {
    pub bus: AudioBus,
    pub attenuation: AudioAttenuation,
    pub ref_distance: f32,
    pub rolloff: f32,
}

impl Default for AudioPlayOptions {
    fn default() -> Self {
        Self {
            bus: AudioBus::Sfx,
            attenuation: AudioAttenuation::Linear,
            ref_distance: 1.0,
            rolloff: 1.0,
        }
    }
}

/// Snapshot of mixer and backend playback state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioStatus {
    pub backend: String,
    pub sample_rate: u32,
    pub active_voices: usize,
    pub master_volume: f32,
    pub muted: bool,
    pub total_played: u64,
    pub recent_labels: Vec<String>,
    #[serde(default)]
    pub bus_volumes: BTreeMap<AudioBus, f32>,
    #[serde(default)]
    pub bus_muted: BTreeMap<AudioBus, bool>,
}

#[derive(Debug)]
struct Voice {
    clip: Arc<AudioClip>,
    frame_pos: f64,
    position: Option<[f32; 3]>,
    volume: f32,
    spatial: bool,
    looped: bool,
    max_distance: f32,
    bus: AudioBus,
    attenuation: AudioAttenuation,
    ref_distance: f32,
    rolloff: f32,
}

/// Deterministic interleaved stereo spatial mixer operating outside simulation state hashing.
#[derive(Debug)]
pub struct AudioEngine {
    backend: String,
    sample_rate: u32,
    next_voice_id: u64,
    voices: BTreeMap<u64, Voice>,
    listener: Listener,
    master_volume: f32,
    muted: bool,
    bus_volumes: BTreeMap<AudioBus, f32>,
    bus_muted: BTreeMap<AudioBus, bool>,
    total_played: u64,
    recent_labels: VecDeque<String>,
}

impl AudioEngine {
    /// Creates a new mixer targeting `sample_rate` with the given backend label.
    pub fn new(backend: impl Into<String>, sample_rate: u32) -> Self {
        let bus_volumes = ALL_BUSES.into_iter().map(|b| (b, 1.0)).collect();
        let bus_muted = ALL_BUSES.into_iter().map(|b| (b, false)).collect();
        Self {
            backend: backend.into(),
            sample_rate: sample_rate.max(1),
            next_voice_id: 1,
            voices: BTreeMap::new(),
            listener: Listener::default(),
            master_volume: 1.0,
            muted: false,
            bus_volumes,
            bus_muted,
            total_played: 0,
            recent_labels: VecDeque::new(),
        }
    }

    /// Starts playing a clip with default [`AudioPlayOptions`] and returns its voice ID.
    pub fn play(&mut self, req: PlayRequest) -> u64 {
        self.play_with_options(req, AudioPlayOptions::default())
    }

    /// Starts playing a clip with explicit bus and spatial attenuation options and returns its voice ID.
    pub fn play_with_options(&mut self, req: PlayRequest, opts: AudioPlayOptions) -> u64 {
        let id = self.next_voice_id;
        self.next_voice_id = self.next_voice_id.saturating_add(1);
        self.total_played = self.total_played.saturating_add(1);

        if self.recent_labels.len() >= MAX_RECENT_LABELS {
            self.recent_labels.pop_front();
        }
        self.recent_labels.push_back(req.label);

        if !req.clip.samples.is_empty() && req.clip.channels > 0 && req.clip.sample_rate > 0 {
            self.voices.insert(
                id,
                Voice {
                    clip: req.clip,
                    frame_pos: 0.0,
                    position: req.position,
                    volume: sanitize_non_neg(req.volume),
                    spatial: req.spatial,
                    looped: req.looped,
                    max_distance: req.max_distance,
                    bus: opts.bus,
                    attenuation: opts.attenuation,
                    ref_distance: opts.ref_distance,
                    rolloff: opts.rolloff,
                },
            );
        }

        id
    }

    /// Stops an active voice by ID, returning `true` if it was playing.
    pub fn stop(&mut self, id: u64) -> bool {
        self.voices.remove(&id).is_some()
    }

    /// Stops all currently active voices.
    pub fn stop_all(&mut self) {
        self.voices.clear();
    }

    /// Updates the listener pose for subsequent rendered blocks.
    pub fn set_listener(&mut self, listener: Listener) {
        self.listener = listener;
    }

    /// Sets master gain clamped to `[0.0, 1.0]`.
    pub fn set_master_volume(&mut self, volume: f32) {
        self.set_bus_volume(AudioBus::Master, volume);
    }

    /// Mutes or unmutes output while continuing to advance voice playback positions.
    pub fn set_muted(&mut self, muted: bool) {
        self.set_bus_muted(AudioBus::Master, muted);
    }

    /// Sets volume for `bus` clamped to `[0.0, 1.0]`. Setting [`AudioBus::Master`] updates `master_volume` directly.
    pub fn set_bus_volume(&mut self, bus: AudioBus, volume: f32) {
        let clamped = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if bus == AudioBus::Master {
            self.master_volume = clamped;
        }
        self.bus_volumes.insert(bus, clamped);
    }

    /// Mutes or unmutes `bus`. Setting [`AudioBus::Master`] updates `muted` directly.
    pub fn set_bus_muted(&mut self, bus: AudioBus, muted: bool) {
        if bus == AudioBus::Master {
            self.muted = muted;
        }
        self.bus_muted.insert(bus, muted);
    }

    /// Returns the configured volume for `bus` in `[0.0, 1.0]`.
    pub fn bus_volume(&self, bus: AudioBus) -> f32 {
        if bus == AudioBus::Master {
            self.master_volume
        } else {
            self.bus_volumes.get(&bus).copied().unwrap_or(1.0)
        }
    }

    /// Returns whether `bus` is currently muted.
    pub fn is_bus_muted(&self, bus: AudioBus) -> bool {
        if bus == AudioBus::Master {
            self.muted
        } else {
            self.bus_muted.get(&bus).copied().unwrap_or(false)
        }
    }

    /// Returns a snapshot of current mixer status.
    pub fn status(&self) -> AudioStatus {
        AudioStatus {
            backend: self.backend.clone(),
            sample_rate: self.sample_rate,
            active_voices: self.voices.len(),
            master_volume: self.master_volume,
            muted: self.muted,
            total_played: self.total_played,
            recent_labels: self.recent_labels.iter().cloned().collect(),
            bus_volumes: self.bus_volumes.clone(),
            bus_muted: self.bus_muted.clone(),
        }
    }

    /// Renders interleaved stereo samples (`[L0, R0, L1, R1, ...]`) into `out`, clamped to `[-1, 1]`.
    pub fn render_stereo_block(&mut self, out: &mut [f32]) {
        out.fill(0.0);
        let frames = out.len() / 2;
        if frames == 0 || self.voices.is_empty() {
            return;
        }

        let listener = self.listener;
        let master_effective = if self.muted { 0.0 } else { self.master_volume };
        let output_sr = f64::from(self.sample_rate);
        let mut finished = Vec::new();

        for (&id, voice) in &mut self.voices {
            let channels = usize::from(voice.clip.channels);
            let clip_frames = voice.clip.samples.len() / channels;
            if clip_frames == 0 {
                finished.push(id);
                continue;
            }

            let bus_gain = effective_bus_gain(&self.bus_volumes, &self.bus_muted, voice.bus);
            let (gain_l, gain_r) = compute_gains(master_effective, bus_gain, voice, &listener);
            let step = f64::from(voice.clip.sample_rate) / output_sr;

            for f in 0..frames {
                if voice.frame_pos >= clip_frames as f64 {
                    if voice.looped {
                        voice.frame_pos = voice.frame_pos.rem_euclid(clip_frames as f64);
                    } else {
                        finished.push(id);
                        break;
                    }
                }

                let idx0 = voice.frame_pos.floor() as usize;
                let frac = (voice.frame_pos - idx0 as f64) as f32;
                let idx1 = if idx0 + 1 < clip_frames {
                    idx0 + 1
                } else if voice.looped {
                    0
                } else {
                    idx0
                };

                let (sl, sr) = sample_frame_pair(
                    &voice.clip.samples,
                    channels,
                    idx0,
                    idx1,
                    frac,
                    voice.spatial,
                );
                out[f * 2] += sl * gain_l;
                out[f * 2 + 1] += sr * gain_r;
                voice.frame_pos += step;
            }
        }

        for id in finished {
            self.voices.remove(&id);
        }

        for sample in out.iter_mut() {
            *sample = if sample.is_finite() {
                sample.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
    }
}

/// Computes deterministic spatial distance attenuation in `[0.0, 1.0]`.
pub fn compute_spatial_attenuation(
    dist: f32,
    ref_distance: f32,
    max_distance: f32,
    rolloff: f32,
    model: AudioAttenuation,
) -> f32 {
    if !dist.is_finite() {
        return 0.0;
    }
    let max_d = if max_distance.is_finite() && max_distance > 0.0 {
        max_distance
    } else {
        DEFAULT_MAX_DISTANCE
    };
    let ref_d = if ref_distance.is_finite() && ref_distance > 0.0 {
        ref_distance.min(max_d * 0.999)
    } else {
        1.0_f32.min(max_d * 0.999)
    };
    let r = if rolloff.is_finite() && rolloff >= 0.0 {
        rolloff
    } else {
        1.0
    };

    if dist <= ref_d {
        return 1.0;
    }
    if dist >= max_d {
        return 0.0;
    }

    let u = ((dist - ref_d) / (max_d - ref_d)).clamp(0.0, 1.0);
    let taper = 1.0 - u * u;
    let raw = match model {
        AudioAttenuation::Linear => 1.0 - u,
        AudioAttenuation::Inverse => (ref_d / (ref_d + r * (dist - ref_d))) * taper,
        AudioAttenuation::Exponential => (dist / ref_d).powf(-r) * taper,
    };
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn effective_bus_gain(
    bus_volumes: &BTreeMap<AudioBus, f32>,
    bus_muted: &BTreeMap<AudioBus, bool>,
    bus: AudioBus,
) -> f32 {
    if bus == AudioBus::Master {
        return 1.0;
    }
    if bus_muted.get(&bus).copied().unwrap_or(false) {
        0.0
    } else {
        bus_volumes.get(&bus).copied().unwrap_or(1.0)
    }
}

fn compute_gains(
    master_effective: f32,
    bus_gain: f32,
    voice: &Voice,
    listener: &Listener,
) -> (f32, f32) {
    let base = master_effective * bus_gain * voice.volume;
    if base == 0.0 {
        return (0.0, 0.0);
    }
    if !voice.spatial {
        return (base, base);
    }
    let Some(src_pos) = voice.position else {
        return (base, base);
    };

    let dx = src_pos[0] - listener.position[0];
    let dy = src_pos[1] - listener.position[1];
    let dz = src_pos[2] - listener.position[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if !dist.is_finite() {
        return (0.0, 0.0);
    }

    let attenuation = compute_spatial_attenuation(
        dist,
        voice.ref_distance,
        voice.max_distance,
        voice.rolloff,
        voice.attenuation,
    );
    if attenuation == 0.0 {
        return (0.0, 0.0);
    }

    let right = normalize_or_default(listener.right, [1.0, 0.0, 0.0]);
    let pan = if dist > 1e-6 {
        let dir = [dx / dist, dy / dist, dz / dist];
        (dir[0] * right[0] + dir[1] * right[1] + dir[2] * right[2]).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let angle = (pan + 1.0) * FRAC_PI_4;
    (
        base * attenuation * angle.cos(),
        base * attenuation * angle.sin(),
    )
}

fn sample_frame_pair(
    samples: &[f32],
    channels: usize,
    idx0: usize,
    idx1: usize,
    frac: f32,
    downmix_mono: bool,
) -> (f32, f32) {
    if channels == 1 {
        let v = lerp(samples[idx0], samples[idx1], frac);
        return (v, v);
    }
    if downmix_mono {
        let a = frame_mono(samples, channels, idx0);
        let b = frame_mono(samples, channels, idx1);
        let v = lerp(a, b, frac);
        return (v, v);
    }
    let l = lerp(samples[idx0 * channels], samples[idx1 * channels], frac);
    let r = lerp(
        samples[idx0 * channels + 1],
        samples[idx1 * channels + 1],
        frac,
    );
    (l, r)
}

fn frame_mono(samples: &[f32], channels: usize, frame_idx: usize) -> f32 {
    let start = frame_idx * channels;
    let end = start + channels;
    let sum: f32 = samples[start..end].iter().copied().sum();
    sum / channels as f32
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn normalize_or_default(v: [f32; 3], default: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq.is_finite() && len_sq > 1e-12 {
        let inv = len_sq.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        default
    }
}

fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}
