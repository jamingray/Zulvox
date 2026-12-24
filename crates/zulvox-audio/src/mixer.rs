use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use zulvox_contract::{AudioAttenuation, AudioBus};

use crate::adaptive::AdaptiveMusicController;
use crate::dsp::{BusDspConfig, BusDspState, SidechainDuckConfig, SidechainState};
use crate::stream::{AudioStreamSource, resolve_loop_frames};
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

/// Bus routing, spatial attenuation, loop points, and cross-scene persistence options for
/// [`AudioEngine::play_with_options`] and [`AudioEngine::play_stream_with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioPlayOptions {
    pub bus: AudioBus,
    pub attenuation: AudioAttenuation,
    pub ref_distance: f32,
    pub rolloff: f32,
    pub loop_start_s: Option<f32>,
    pub loop_end_s: Option<f32>,
    pub loop_start_sample: Option<u64>,
    pub loop_end_sample: Option<u64>,
    pub persistent: bool,
}

impl Default for AudioPlayOptions {
    fn default() -> Self {
        Self {
            bus: AudioBus::Sfx,
            attenuation: AudioAttenuation::Linear,
            ref_distance: 1.0,
            rolloff: 1.0,
            loop_start_s: None,
            loop_end_s: None,
            loop_start_sample: None,
            loop_end_sample: None,
            persistent: false,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_music_state: Option<String>,
}

#[derive(Debug)]
struct Voice {
    clip: Arc<AudioClip>,
    frame_pos: f64,
    position: Option<[f32; 3]>,
    volume: f32,
    spatial: bool,
    looped: bool,
    loop_start_frame: u64,
    loop_end_frame: Option<u64>,
    persistent: bool,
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
    bus_dsp: BTreeMap<AudioBus, BusDspState>,
    sidechains: Vec<SidechainState>,
    adaptive_music: Option<AdaptiveMusicController>,
    stream_voices: BTreeMap<u64, StreamVoice>,
    total_played: u64,
    recent_labels: VecDeque<String>,
}

#[derive(Debug)]
struct StreamVoice {
    source: AudioStreamSource,
    volume: f32,
    bus: AudioBus,
    scratch: Vec<f32>,
}

impl AudioEngine {
    /// Creates a new mixer targeting `sample_rate` with the given backend label.
    pub fn new(backend: impl Into<String>, sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let bus_volumes = ALL_BUSES.into_iter().map(|b| (b, 1.0)).collect();
        let bus_muted = ALL_BUSES.into_iter().map(|b| (b, false)).collect();
        let bus_dsp = ALL_BUSES
            .into_iter()
            .map(|b| (b, BusDspState::new(sr)))
            .collect();
        Self {
            backend: backend.into(),
            sample_rate: sr,
            next_voice_id: 1,
            voices: BTreeMap::new(),
            listener: Listener::default(),
            master_volume: 1.0,
            muted: false,
            bus_volumes,
            bus_muted,
            bus_dsp,
            sidechains: Vec::new(),
            adaptive_music: None,
            stream_voices: BTreeMap::new(),
            total_played: 0,
            recent_labels: VecDeque::new(),
        }
    }

    /// Configures per-bus stereo DSP filter and reverb chain.
    pub fn set_bus_dsp(&mut self, bus: AudioBus, cfg: BusDspConfig) {
        let sr = self.sample_rate;
        let entry = self
            .bus_dsp
            .entry(bus)
            .or_insert_with(|| BusDspState::new(sr));
        entry.apply(cfg, sr);
    }

    /// Adds or replaces a sidechain ducking rule (`source_bus` attenuating `target_bus`).
    pub fn set_sidechain_duck(&mut self, cfg: SidechainDuckConfig) {
        self.sidechains.retain(|s| {
            !(s.config.source_bus == cfg.source_bus && s.config.target_bus == cfg.target_bus)
        });
        self.sidechains.push(SidechainState::new(cfg));
    }

    pub fn clear_sidechain_duck(&mut self, target_bus: AudioBus) {
        self.sidechains
            .retain(|s| s.config.target_bus != target_bus);
    }

    pub fn set_adaptive_music(&mut self, ctrl: Option<AdaptiveMusicController>) {
        self.adaptive_music = ctrl;
    }

    pub fn set_adaptive_music_state(&mut self, state: &str) {
        if let Some(ref mut ctrl) = self.adaptive_music {
            ctrl.request_state(state);
        }
    }

    /// Opens a chunked disk-streamed PCM16 WAV voice on `bus` with default options.
    pub fn play_stream(
        &mut self,
        source: AudioStreamSource,
        label: impl Into<String>,
        volume: f32,
        bus: AudioBus,
    ) -> u64 {
        self.play_stream_with_options(
            source,
            label,
            volume,
            bus,
            AudioPlayOptions {
                bus,
                ..AudioPlayOptions::default()
            },
        )
    }

    /// Opens a chunked disk-streamed PCM16 WAV voice on `bus` with loop points and persistence options.
    pub fn play_stream_with_options(
        &mut self,
        mut source: AudioStreamSource,
        label: impl Into<String>,
        volume: f32,
        bus: AudioBus,
        opts: AudioPlayOptions,
    ) -> u64 {
        let id = self.next_voice_id;
        self.next_voice_id = self.next_voice_id.saturating_add(1);
        self.total_played = self.total_played.saturating_add(1);
        if self.recent_labels.len() >= MAX_RECENT_LABELS {
            self.recent_labels.pop_front();
        }
        self.recent_labels.push_back(label.into());
        source.set_loop_points(
            opts.loop_start_s,
            opts.loop_end_s,
            opts.loop_start_sample,
            opts.loop_end_sample,
        );
        if opts.persistent {
            source.persistent = true;
        }
        self.stream_voices.insert(
            id,
            StreamVoice {
                source,
                volume: sanitize_non_neg(volume),
                bus,
                scratch: Vec::new(),
            },
        );
        id
    }

    /// Starts playing a clip with default [`AudioPlayOptions`] and returns its voice ID.
    pub fn play(&mut self, req: PlayRequest) -> u64 {
        self.play_with_options(req, AudioPlayOptions::default())
    }

    /// Starts playing a clip with explicit bus, spatial attenuation, loop points, and persistence options.
    pub fn play_with_options(&mut self, req: PlayRequest, opts: AudioPlayOptions) -> u64 {
        let id = self.next_voice_id;
        self.next_voice_id = self.next_voice_id.saturating_add(1);
        self.total_played = self.total_played.saturating_add(1);

        if self.recent_labels.len() >= MAX_RECENT_LABELS {
            self.recent_labels.pop_front();
        }
        self.recent_labels.push_back(req.label);

        if !req.clip.samples.is_empty() && req.clip.channels > 0 && req.clip.sample_rate > 0 {
            let (loop_start_frame, loop_end_frame) = resolve_loop_frames(
                req.clip.sample_rate,
                opts.loop_start_s,
                opts.loop_end_s,
                opts.loop_start_sample,
                opts.loop_end_sample,
            );
            self.voices.insert(
                id,
                Voice {
                    clip: req.clip,
                    frame_pos: 0.0,
                    position: req.position,
                    volume: sanitize_non_neg(req.volume),
                    spatial: req.spatial,
                    looped: req.looped,
                    loop_start_frame,
                    loop_end_frame,
                    persistent: opts.persistent,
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
        let a = self.voices.remove(&id).is_some();
        let b = self.stream_voices.remove(&id).is_some();
        a || b
    }

    /// Stops all active voices routed to `bus`. Clearing [`AudioBus::Music`] also clears `adaptive_music`.
    pub fn stop_bus(&mut self, bus: AudioBus) {
        self.voices.retain(|_, v| v.bus != bus);
        self.stream_voices.retain(|_, sv| sv.bus != bus);
        if bus == AudioBus::Music {
            self.adaptive_music = None;
        }
    }

    /// Stops all non-persistent voices and clears non-persistent adaptive music across scene transitions.
    pub fn stop_non_persistent(&mut self) {
        self.voices.retain(|_, v| v.persistent);
        self.stream_voices.retain(|_, sv| sv.source.persistent);
        if let Some(ref am) = self.adaptive_music
            && !am.persistent
        {
            self.adaptive_music = None;
        }
    }

    /// Resets an active voice or stream back to its `loop_start_frame` (default `0`).
    pub fn restart_voice(&mut self, voice_id: u64) {
        if let Some(voice) = self.voices.get_mut(&voice_id) {
            let channels = usize::from(voice.clip.channels).max(1);
            let clip_frames = voice.clip.samples.len() / channels;
            if clip_frames == 0 {
                voice.frame_pos = 0.0;
            } else {
                let eff_end = voice
                    .loop_end_frame
                    .unwrap_or(clip_frames as u64)
                    .min(clip_frames as u64)
                    .max(1);
                let target = voice.loop_start_frame.min(eff_end.saturating_sub(1));
                voice.frame_pos = target as f64;
            }
            return;
        }
        if let Some(sv) = self.stream_voices.get_mut(&voice_id) {
            let target = if sv.source.total_frames == 0 {
                0
            } else {
                sv.source.effective_loop_bounds().0
            };
            let _ = sv.source.seek_frame(target);
        }
    }

    /// Restarts a named stem in the active [`AdaptiveMusicController`] from its `loop_start_frame` (or `0`).
    pub fn restart_adaptive_stem(&mut self, stem_name: &str) -> bool {
        let voice_id = self
            .adaptive_music
            .as_ref()
            .and_then(|am| am.voice_id_for_stem(stem_name));
        if let Some(vid) = voice_id {
            self.restart_voice(vid);
            true
        } else {
            false
        }
    }

    /// Stops all currently active voices.
    pub fn stop_all(&mut self) {
        self.voices.clear();
        self.stream_voices.clear();
        self.adaptive_music = None;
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
            active_voices: self.voices.len() + self.stream_voices.len(),
            master_volume: self.master_volume,
            muted: self.muted,
            total_played: self.total_played,
            recent_labels: self.recent_labels.iter().cloned().collect(),
            bus_volumes: self.bus_volumes.clone(),
            bus_muted: self.bus_muted.clone(),
            adaptive_music_state: self.adaptive_music.as_ref().map(|m| m.active_state.clone()),
        }
    }

    /// Renders interleaved stereo samples (`[L0, R0, L1, R1, ...]`) into `out`,
    /// running per-bus DSP (biquad LP/HP + reverb), sidechain ducking, and clamping to `[-1, 1]`.
    pub fn render_stereo_block(&mut self, out: &mut [f32]) {
        out.fill(0.0);
        let frames = out.len() / 2;
        if frames == 0 {
            return;
        }
        let pending_restarts = if let Some(ref mut am) = self.adaptive_music {
            am.advance(frames, self.sample_rate);
            am.drain_pending_restarts()
        } else {
            Vec::new()
        };
        for vid in pending_restarts {
            self.restart_voice(vid);
        }
        if self.voices.is_empty() && self.stream_voices.is_empty() {
            return;
        }

        let bus_idx = |bus: AudioBus| -> usize {
            match bus {
                AudioBus::Master => 0,
                AudioBus::Music => 1,
                AudioBus::Sfx => 2,
                AudioBus::Ambient => 3,
                AudioBus::Ui => 4,
            }
        };

        let sample_len = frames * 2;
        let mut bus_bufs = [
            vec![0.0_f32; sample_len],
            vec![0.0_f32; sample_len],
            vec![0.0_f32; sample_len],
            vec![0.0_f32; sample_len],
            vec![0.0_f32; sample_len],
        ];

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
            let stem_gain = self
                .adaptive_music
                .as_ref()
                .and_then(|am| am.stem_gain_for_voice(id))
                .unwrap_or(1.0);
            let bus_gain = effective_bus_gain(&self.bus_volumes, &self.bus_muted, voice.bus);
            let (gl_raw, gr_raw) = compute_gains(1.0, bus_gain * stem_gain, voice, &listener);
            let step = f64::from(voice.clip.sample_rate) / output_sr;
            let dst = &mut bus_bufs[bus_idx(voice.bus)];
            let eff_end = if voice.looped {
                voice
                    .loop_end_frame
                    .unwrap_or(clip_frames as u64)
                    .min(clip_frames as u64)
                    .max(1) as usize
            } else {
                clip_frames
            };
            let eff_start = if voice.looped {
                (voice.loop_start_frame as usize).min(eff_end.saturating_sub(1))
            } else {
                0
            };
            let loop_len = (eff_end - eff_start).max(1) as f64;

            for f in 0..frames {
                if voice.frame_pos >= eff_end as f64 {
                    if voice.looped {
                        voice.frame_pos = eff_start as f64
                            + (voice.frame_pos - eff_end as f64).rem_euclid(loop_len);
                    } else {
                        finished.push(id);
                        break;
                    }
                }
                let idx0 = voice.frame_pos.floor() as usize;
                let frac = (voice.frame_pos - idx0 as f64) as f32;
                let idx1 = if voice.looped {
                    if idx0 + 1 >= eff_end {
                        eff_start
                    } else {
                        idx0 + 1
                    }
                } else if idx0 + 1 < clip_frames {
                    idx0 + 1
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
                dst[f * 2] += sl * gl_raw;
                dst[f * 2 + 1] += sr * gr_raw;
                voice.frame_pos += step;
            }
        }
        for id in finished {
            self.voices.remove(&id);
        }

        let mut finished_streams = Vec::new();
        for (&id, sv) in &mut self.stream_voices {
            if sv.scratch.len() != sample_len {
                sv.scratch.resize(sample_len, 0.0);
            }
            let read_frames = sv.source.read_stereo_frames(&mut sv.scratch[..sample_len]);
            if read_frames == 0 {
                finished_streams.push(id);
                continue;
            }
            let stem_gain = self
                .adaptive_music
                .as_ref()
                .and_then(|am| am.stem_gain_for_voice(id))
                .unwrap_or(1.0);
            let bus_gain = effective_bus_gain(&self.bus_volumes, &self.bus_muted, sv.bus);
            let gain = bus_gain * sv.volume * stem_gain;
            let dst = &mut bus_bufs[bus_idx(sv.bus)];
            for f in 0..read_frames {
                dst[f * 2] += sv.scratch[f * 2] * gain;
                dst[f * 2 + 1] += sv.scratch[f * 2 + 1] * gain;
            }
            if read_frames < frames && !sv.source.looped {
                finished_streams.push(id);
            }
        }
        for id in finished_streams {
            self.stream_voices.remove(&id);
        }

        // Apply per-bus DSP chain (HP -> LP -> Reverb).
        for bus in ALL_BUSES {
            if let Some(dsp) = self.bus_dsp.get_mut(&bus) {
                dsp.process_buffer(&mut bus_bufs[bus_idx(bus)]);
            }
        }

        // Apply sidechain bus ducking multipliers.
        let mut bus_duck_gains = [1.0_f32; 5];
        for sc in &mut self.sidechains {
            let src_i = bus_idx(sc.config.source_bus);
            let tgt_i = bus_idx(sc.config.target_bus);
            let g = sc.update_gain(&bus_bufs[src_i], frames, self.sample_rate);
            bus_duck_gains[tgt_i] *= g;
        }

        // Sum all buses into output with master volume & hard clamp.
        for (bi, buf) in bus_bufs.iter().enumerate() {
            let g = master_effective * bus_duck_gains[bi];
            if g <= 0.0 {
                continue;
            }
            for i in 0..sample_len {
                out[i] += buf[i] * g;
            }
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
