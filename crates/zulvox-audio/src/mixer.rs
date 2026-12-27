use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::FRAC_PI_4;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use zulvox_contract::{AudioAttenuation, AudioBus};

use crate::adaptive::AdaptiveMusicController;
use crate::dsp::{BusDspConfig, BusDspState, SidechainDuckConfig, SidechainState};
use crate::ring::SpscProducer;
use crate::stream::{AudioStreamSource, StreamPrefetcher, StreamPull, resolve_loop_frames};
use crate::wav::AudioClip;

/// Default stereo output sample rate used by [`AudioEngine`] and synth presets.
pub const SAMPLE_RATE: u32 = 48_000;

/// Preallocated per-block frame capacity in [`AudioEngine`] for allocation-free callbacks.
pub const MAX_CALLBACK_FRAMES: usize = 4_096;

const MAX_RECENT_LABELS: usize = 16;
const DEFAULT_MAX_DISTANCE: f32 = 20.0;
const PREALLOC_VOICES: usize = 64;
const PREALLOC_STREAMS: usize = 32;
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
    #[serde(default)]
    pub callback_underruns: u64,
    #[serde(default)]
    pub stream_underruns: u64,
}

/// Unified fractional-rate linear resampler cursor shared by decoded clips and streaming voices.
#[derive(Debug, Clone)]
pub(crate) struct ResampledSourceCursor {
    step: f64,
    frac_pos: f64,
    curr_frame: [f32; 2],
    next_frame: [f32; 2],
    initialized: bool,
    has_next: bool,
    on_last_frame: bool,
    finished: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CursorBlockOutcome {
    Continue,
    Finished,
    Underrun,
}

impl ResampledSourceCursor {
    pub fn new(source_sr: u32, output_sr: u32) -> Self {
        let s_sr = f64::from(source_sr.max(1));
        let o_sr = f64::from(output_sr.max(1));
        Self {
            step: s_sr / o_sr,
            frac_pos: 0.0,
            curr_frame: [0.0, 0.0],
            next_frame: [0.0, 0.0],
            initialized: false,
            has_next: false,
            on_last_frame: false,
            finished: false,
        }
    }

    pub fn reset(&mut self) {
        self.frac_pos = 0.0;
        self.curr_frame = [0.0, 0.0];
        self.next_frame = [0.0, 0.0];
        self.initialized = false;
        self.has_next = false;
        self.on_last_frame = false;
        self.finished = false;
    }

    /// Renders up to `frames` stereo frames by accumulating `sample * (gain_l, gain_r)` into `dst`.
    /// Never allocates on the heap.
    #[inline]
    pub fn mix_block<F>(
        &mut self,
        dst: &mut [f32],
        frames: usize,
        gain_l: f32,
        gain_r: f32,
        mut pull_next: F,
    ) -> CursorBlockOutcome
    where
        F: FnMut() -> StreamPull,
    {
        if self.finished {
            return CursorBlockOutcome::Finished;
        }

        if !self.initialized {
            match pull_next() {
                StreamPull::Frame(f0) => {
                    self.curr_frame = f0;
                    self.initialized = true;
                    self.has_next = false;
                    self.on_last_frame = false;
                }
                StreamPull::EndOfStream => {
                    self.finished = true;
                    return CursorBlockOutcome::Finished;
                }
                StreamPull::Underrun => {
                    return CursorBlockOutcome::Underrun;
                }
            }
        }

        for f in 0..frames {
            if !self.has_next {
                match pull_next() {
                    StreamPull::Frame(f1) => {
                        self.next_frame = f1;
                        self.has_next = true;
                    }
                    StreamPull::EndOfStream => {
                        self.next_frame = self.curr_frame;
                        self.has_next = true;
                        self.on_last_frame = true;
                    }
                    StreamPull::Underrun => {
                        return CursorBlockOutcome::Underrun;
                    }
                }
            }

            let t = self.frac_pos as f32;
            let sl = lerp(self.curr_frame[0], self.next_frame[0], t);
            let sr = lerp(self.curr_frame[1], self.next_frame[1], t);
            dst[f * 2] += sl * gain_l;
            dst[f * 2 + 1] += sr * gain_r;

            self.frac_pos += self.step;
            while self.frac_pos >= 1.0 {
                if self.on_last_frame {
                    self.finished = true;
                    return CursorBlockOutcome::Finished;
                }
                self.frac_pos -= 1.0;
                self.curr_frame = self.next_frame;
                self.has_next = false;
                match pull_next() {
                    StreamPull::Frame(f_next) => {
                        self.next_frame = f_next;
                        self.has_next = true;
                    }
                    StreamPull::EndOfStream => {
                        self.next_frame = self.curr_frame;
                        self.has_next = true;
                        self.on_last_frame = true;
                    }
                    StreamPull::Underrun => {
                        // Preserve `curr_frame`, `frac_pos`, and `has_next = false` so the
                        // next block seamlessly pulls `next_frame` once data arrives.
                        return CursorBlockOutcome::Underrun;
                    }
                }
            }
        }

        CursorBlockOutcome::Continue
    }
}

#[derive(Debug)]
struct Voice {
    clip: Arc<AudioClip>,
    clip_cursor: usize,
    cursor: ResampledSourceCursor,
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

#[derive(Debug)]
struct StreamVoice {
    prefetcher: StreamPrefetcher,
    cursor: ResampledSourceCursor,
    volume: f32,
    bus: AudioBus,
}

/// Lock-free mixer command issued from the control thread to an audio callback-owned [`AudioEngine`].
#[derive(Debug)]
pub(crate) enum AudioCommand {
    Play {
        id: u64,
        clip: Arc<AudioClip>,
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
    },
    PlayStream {
        id: u64,
        prefetcher: StreamPrefetcher,
        volume: f32,
        bus: AudioBus,
    },
    Stop(u64),
    StopBus(AudioBus),
    StopNonPersistent,
    RestartVoice(u64),
    SetListener(Listener),
    SetBusVolume(AudioBus, f32),
    SetBusMuted(AudioBus, bool),
    SetBusDsp(AudioBus, BusDspConfig),
    SetSidechainDuck(SidechainDuckConfig),
    ClearSidechainDuck(AudioBus),
    SetAdaptiveMusic(Option<AdaptiveMusicController>),
    SetAdaptiveMusicState(String),
}

/// Heap-owning resources retired on the audio thread so the control thread drops/joins them off-thread.
#[derive(Debug)]
pub(crate) enum RetiredAudioResource {
    Clip(Arc<AudioClip>),
    Stream(StreamPrefetcher),
    Adaptive(AdaptiveMusicController),
    Text(String),
}

impl RetiredAudioResource {
    pub fn drop_off_thread(self) {
        match self {
            Self::Clip(c) => drop(c),
            Self::Stream(s) => drop(s),
            Self::Adaptive(a) => drop(a),
            Self::Text(t) => drop(t),
        }
    }
}

/// Deterministic interleaved stereo spatial mixer operating outside simulation state hashing.
#[derive(Debug)]
pub struct AudioEngine {
    backend: String,
    sample_rate: u32,
    next_voice_id: u64,
    voices: Vec<(u64, Voice)>,
    stream_voices: Vec<(u64, StreamVoice)>,
    finished_ids: Vec<u64>,
    pending_restarts_buf: Vec<u64>,
    listener: Listener,
    master_volume: f32,
    muted: bool,
    bus_volumes: [f32; 5],
    bus_muted: [bool; 5],
    bus_dsp: [BusDspState; 5],
    bus_bufs: [Vec<f32>; 5],
    sidechains: Vec<SidechainState>,
    adaptive_music: Option<AdaptiveMusicController>,
    total_played: u64,
    recent_labels: VecDeque<String>,
    callback_underruns: Arc<AtomicU64>,
    stream_underruns: Arc<AtomicU64>,
}

#[inline]
fn bus_idx(bus: AudioBus) -> usize {
    match bus {
        AudioBus::Master => 0,
        AudioBus::Music => 1,
        AudioBus::Sfx => 2,
        AudioBus::Ambient => 3,
        AudioBus::Ui => 4,
    }
}

impl AudioEngine {
    /// Creates a new mixer targeting `sample_rate` with the given backend label.
    pub fn new(backend: impl Into<String>, sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let init_buf_len = MAX_CALLBACK_FRAMES * 2;
        Self {
            backend: backend.into(),
            sample_rate: sr,
            next_voice_id: 1,
            voices: Vec::with_capacity(PREALLOC_VOICES),
            stream_voices: Vec::with_capacity(PREALLOC_STREAMS),
            finished_ids: Vec::with_capacity(PREALLOC_VOICES),
            pending_restarts_buf: Vec::with_capacity(64),
            listener: Listener::default(),
            master_volume: 1.0,
            muted: false,
            bus_volumes: [1.0; 5],
            bus_muted: [false; 5],
            bus_dsp: [
                BusDspState::new(sr),
                BusDspState::new(sr),
                BusDspState::new(sr),
                BusDspState::new(sr),
                BusDspState::new(sr),
            ],
            bus_bufs: [
                vec![0.0_f32; init_buf_len],
                vec![0.0_f32; init_buf_len],
                vec![0.0_f32; init_buf_len],
                vec![0.0_f32; init_buf_len],
                vec![0.0_f32; init_buf_len],
            ],
            sidechains: Vec::with_capacity(8),
            adaptive_music: None,
            total_played: 0,
            recent_labels: VecDeque::with_capacity(MAX_RECENT_LABELS),
            callback_underruns: Arc::new(AtomicU64::new(0)),
            stream_underruns: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns shared atomic underrun counters `(callback_underruns, stream_underruns)`.
    pub fn underrun_counters(&self) -> (Arc<AtomicU64>, Arc<AtomicU64>) {
        (
            Arc::clone(&self.callback_underruns),
            Arc::clone(&self.stream_underruns),
        )
    }

    /// Returns the number of stream underrun events observed so far.
    pub fn stream_underruns(&self) -> u64 {
        self.stream_underruns.load(Ordering::Relaxed)
    }

    /// Returns the number of callback underrun events observed so far.
    pub fn callback_underruns(&self) -> u64 {
        self.callback_underruns.load(Ordering::Relaxed)
    }

    /// Returns the total active voice + stream count without allocating.
    pub fn active_voice_count(&self) -> usize {
        self.voices.len() + self.stream_voices.len()
    }

    /// Returns the active adaptive music state name, if any.
    pub fn adaptive_music_state_name(&self) -> Option<&str> {
        self.adaptive_music
            .as_ref()
            .map(|m| m.active_state.as_str())
    }

    /// Waits on the control thread for all active streams to buffer at least `min_frames` (or reach EOF).
    pub fn wait_for_streams_warmup(&self, min_frames: usize, timeout: Duration) -> bool {
        let mut all_ok = true;
        for (_, sv) in &self.stream_voices {
            if !sv.prefetcher.wait_for_warmup(min_frames, timeout) {
                all_ok = false;
            }
        }
        all_ok
    }

    /// Configures per-bus stereo DSP filter and reverb chain.
    pub fn set_bus_dsp(&mut self, bus: AudioBus, cfg: BusDspConfig) {
        self.bus_dsp[bus_idx(bus)].apply(cfg, self.sample_rate);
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
        self.push_recent_label(label.into());
        source.set_loop_points(
            opts.loop_start_s,
            opts.loop_end_s,
            opts.loop_start_sample,
            opts.loop_end_sample,
        );
        if opts.persistent {
            source.persistent = true;
        }
        let prefetcher = StreamPrefetcher::spawn(source);
        self.insert_stream_voice(id, prefetcher, volume, bus);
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
        self.push_recent_label(req.label);

        if !req.clip.samples.is_empty() && req.clip.channels > 0 && req.clip.sample_rate > 0 {
            let (loop_start_frame, loop_end_frame) = resolve_loop_frames(
                req.clip.sample_rate,
                opts.loop_start_s,
                opts.loop_end_s,
                opts.loop_start_sample,
                opts.loop_end_sample,
            );
            let cursor = ResampledSourceCursor::new(req.clip.sample_rate, self.sample_rate);
            self.insert_voice(
                id,
                Voice {
                    clip: req.clip,
                    clip_cursor: 0,
                    cursor,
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

    fn push_recent_label(&mut self, label: String) {
        if self.recent_labels.len() >= MAX_RECENT_LABELS {
            self.recent_labels.pop_front();
        }
        self.recent_labels.push_back(label);
    }

    fn insert_voice(&mut self, id: u64, voice: Voice) {
        if let Some(last) = self.voices.last()
            && last.0 < id
        {
            self.voices.push((id, voice));
            return;
        }
        let pos = self
            .voices
            .binary_search_by_key(&id, |(vid, _)| *vid)
            .unwrap_or_else(|p| p);
        self.voices.insert(pos, (id, voice));
    }

    fn insert_stream_voice(
        &mut self,
        id: u64,
        prefetcher: StreamPrefetcher,
        volume: f32,
        bus: AudioBus,
    ) {
        let cursor = ResampledSourceCursor::new(prefetcher.sample_rate, self.sample_rate);
        let sv = StreamVoice {
            prefetcher,
            cursor,
            volume: sanitize_non_neg(volume),
            bus,
        };
        if let Some(last) = self.stream_voices.last()
            && last.0 < id
        {
            self.stream_voices.push((id, sv));
            return;
        }
        let pos = self
            .stream_voices
            .binary_search_by_key(&id, |(vid, _)| *vid)
            .unwrap_or_else(|p| p);
        self.stream_voices.insert(pos, (id, sv));
    }

    /// Stops an active voice by ID, returning `true` if it was playing.
    pub fn stop(&mut self, id: u64) -> bool {
        self.stop_with_retire(id, None)
    }

    fn stop_with_retire(
        &mut self,
        id: u64,
        mut retire: Option<&mut SpscProducer<RetiredAudioResource>>,
    ) -> bool {
        let mut stopped = false;
        if let Some(pos) = self.voices.iter().position(|(vid, _)| *vid == id) {
            let (_, v) = self.voices.remove(pos);
            if let Some(ref mut tx) = retire {
                let _ = tx.push(RetiredAudioResource::Clip(v.clip));
            }
            stopped = true;
        }
        if let Some(pos) = self.stream_voices.iter().position(|(vid, _)| *vid == id) {
            let (_, sv) = self.stream_voices.remove(pos);
            if let Some(ref mut tx) = retire {
                let _ = tx.push(RetiredAudioResource::Stream(sv.prefetcher));
            }
            stopped = true;
        }
        stopped
    }

    /// Stops all active voices routed to `bus`. Clearing [`AudioBus::Music`] also clears `adaptive_music`.
    pub fn stop_bus(&mut self, bus: AudioBus) {
        self.stop_bus_with_retire(bus, None);
    }

    fn stop_bus_with_retire(
        &mut self,
        bus: AudioBus,
        mut retire: Option<&mut SpscProducer<RetiredAudioResource>>,
    ) {
        let mut i = 0;
        while i < self.voices.len() {
            if self.voices[i].1.bus == bus {
                let (_, v) = self.voices.remove(i);
                if let Some(ref mut tx) = retire {
                    let _ = tx.push(RetiredAudioResource::Clip(v.clip));
                }
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < self.stream_voices.len() {
            if self.stream_voices[j].1.bus == bus {
                let (_, sv) = self.stream_voices.remove(j);
                if let Some(ref mut tx) = retire {
                    let _ = tx.push(RetiredAudioResource::Stream(sv.prefetcher));
                }
            } else {
                j += 1;
            }
        }
        if bus == AudioBus::Music
            && let Some(am) = self.adaptive_music.take()
            && let Some(tx) = retire
        {
            let _ = tx.push(RetiredAudioResource::Adaptive(am));
        }
    }

    /// Stops all non-persistent voices and clears non-persistent adaptive music across scene transitions.
    pub fn stop_non_persistent(&mut self) {
        self.stop_non_persistent_with_retire(None);
    }

    fn stop_non_persistent_with_retire(
        &mut self,
        mut retire: Option<&mut SpscProducer<RetiredAudioResource>>,
    ) {
        let mut i = 0;
        while i < self.voices.len() {
            if !self.voices[i].1.persistent {
                let (_, v) = self.voices.remove(i);
                if let Some(ref mut tx) = retire {
                    let _ = tx.push(RetiredAudioResource::Clip(v.clip));
                }
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < self.stream_voices.len() {
            if !self.stream_voices[j].1.prefetcher.persistent {
                let (_, sv) = self.stream_voices.remove(j);
                if let Some(ref mut tx) = retire {
                    let _ = tx.push(RetiredAudioResource::Stream(sv.prefetcher));
                }
            } else {
                j += 1;
            }
        }
        if let Some(ref am) = self.adaptive_music
            && !am.persistent
            && let Some(am_owned) = self.adaptive_music.take()
            && let Some(tx) = retire
        {
            let _ = tx.push(RetiredAudioResource::Adaptive(am_owned));
        }
    }

    /// Resets an active voice or stream back to its `loop_start_frame` (default `0`).
    pub fn restart_voice(&mut self, voice_id: u64) {
        self.restart_voice_inner(voice_id, true);
    }

    pub(crate) fn restart_voice_nonblocking(&mut self, voice_id: u64) {
        self.restart_voice_inner(voice_id, false);
    }

    fn restart_voice_inner(&mut self, voice_id: u64, blocking_stream_seek: bool) {
        if let Some((_, voice)) = self.voices.iter_mut().find(|(id, _)| *id == voice_id) {
            let channels = usize::from(voice.clip.channels).max(1);
            let clip_frames = voice.clip.samples.len() / channels;
            if clip_frames == 0 {
                voice.clip_cursor = 0;
            } else {
                let eff_end = voice
                    .loop_end_frame
                    .unwrap_or(clip_frames as u64)
                    .min(clip_frames as u64)
                    .max(1);
                let target = voice.loop_start_frame.min(eff_end.saturating_sub(1));
                voice.clip_cursor = target as usize;
            }
            voice.cursor.reset();
            return;
        }
        if let Some((_, sv)) = self
            .stream_voices
            .iter_mut()
            .find(|(id, _)| *id == voice_id)
        {
            let target = sv.prefetcher.loop_start_frame();
            sv.cursor.reset();
            if blocking_stream_seek {
                sv.prefetcher.seek_blocking(target);
            } else {
                sv.prefetcher.seek_nonblocking(target);
            }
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
        self.bus_volumes[bus_idx(bus)] = clamped;
    }

    /// Mutes or unmutes `bus`. Setting [`AudioBus::Master`] updates `muted` directly.
    pub fn set_bus_muted(&mut self, bus: AudioBus, muted: bool) {
        if bus == AudioBus::Master {
            self.muted = muted;
        }
        self.bus_muted[bus_idx(bus)] = muted;
    }

    /// Returns the configured volume for `bus` in `[0.0, 1.0]`.
    pub fn bus_volume(&self, bus: AudioBus) -> f32 {
        if bus == AudioBus::Master {
            self.master_volume
        } else {
            self.bus_volumes[bus_idx(bus)]
        }
    }

    /// Returns whether `bus` is currently muted.
    pub fn is_bus_muted(&self, bus: AudioBus) -> bool {
        if bus == AudioBus::Master {
            self.muted
        } else {
            self.bus_muted[bus_idx(bus)]
        }
    }

    /// Returns a snapshot of current mixer status.
    pub fn status(&self) -> AudioStatus {
        let bus_volumes = ALL_BUSES
            .into_iter()
            .map(|b| (b, self.bus_volumes[bus_idx(b)]))
            .collect();
        let bus_muted = ALL_BUSES
            .into_iter()
            .map(|b| (b, self.bus_muted[bus_idx(b)]))
            .collect();
        AudioStatus {
            backend: self.backend.clone(),
            sample_rate: self.sample_rate,
            active_voices: self.voices.len() + self.stream_voices.len(),
            master_volume: self.master_volume,
            muted: self.muted,
            total_played: self.total_played,
            recent_labels: self.recent_labels.iter().cloned().collect(),
            bus_volumes,
            bus_muted,
            adaptive_music_state: self.adaptive_music.as_ref().map(|m| m.active_state.clone()),
            callback_underruns: self.callback_underruns.load(Ordering::Relaxed),
            stream_underruns: self.stream_underruns.load(Ordering::Relaxed),
        }
    }

    /// Drains all pending lock-free commands from the control thread without locking or allocating.
    pub(crate) fn drain_commands(
        &mut self,
        cmd_rx: &mut crate::ring::SpscConsumer<AudioCommand>,
        mut retire: Option<&mut SpscProducer<RetiredAudioResource>>,
    ) {
        while let Some(cmd) = cmd_rx.pop() {
            match cmd {
                AudioCommand::Play {
                    id,
                    clip,
                    position,
                    volume,
                    spatial,
                    looped,
                    loop_start_frame,
                    loop_end_frame,
                    persistent,
                    max_distance,
                    bus,
                    attenuation,
                    ref_distance,
                    rolloff,
                } => {
                    self.total_played = self.total_played.saturating_add(1);
                    if !clip.samples.is_empty() && clip.channels > 0 && clip.sample_rate > 0 {
                        let cursor = ResampledSourceCursor::new(clip.sample_rate, self.sample_rate);
                        self.insert_voice(
                            id,
                            Voice {
                                clip,
                                clip_cursor: 0,
                                cursor,
                                position,
                                volume: sanitize_non_neg(volume),
                                spatial,
                                looped,
                                loop_start_frame,
                                loop_end_frame,
                                persistent,
                                max_distance,
                                bus,
                                attenuation,
                                ref_distance,
                                rolloff,
                            },
                        );
                    } else if let Some(ref mut tx) = retire {
                        let _ = tx.push(RetiredAudioResource::Clip(clip));
                    }
                }
                AudioCommand::PlayStream {
                    id,
                    prefetcher,
                    volume,
                    bus,
                } => {
                    self.total_played = self.total_played.saturating_add(1);
                    if prefetcher.total_frames > 0 {
                        self.insert_stream_voice(id, prefetcher, volume, bus);
                    } else if let Some(ref mut tx) = retire {
                        let _ = tx.push(RetiredAudioResource::Stream(prefetcher));
                    }
                }
                AudioCommand::Stop(id) => {
                    self.stop_with_retire(id, retire.as_deref_mut());
                }
                AudioCommand::StopBus(bus) => {
                    self.stop_bus_with_retire(bus, retire.as_deref_mut());
                }
                AudioCommand::StopNonPersistent => {
                    self.stop_non_persistent_with_retire(retire.as_deref_mut());
                }
                AudioCommand::RestartVoice(id) => {
                    self.restart_voice_nonblocking(id);
                }
                AudioCommand::SetListener(listener) => {
                    self.set_listener(listener);
                }
                AudioCommand::SetBusVolume(bus, volume) => {
                    self.set_bus_volume(bus, volume);
                }
                AudioCommand::SetBusMuted(bus, muted) => {
                    self.set_bus_muted(bus, muted);
                }
                AudioCommand::SetBusDsp(bus, cfg) => {
                    self.set_bus_dsp(bus, cfg);
                }
                AudioCommand::SetSidechainDuck(cfg) => {
                    self.set_sidechain_duck(cfg);
                }
                AudioCommand::ClearSidechainDuck(bus) => {
                    self.clear_sidechain_duck(bus);
                }
                AudioCommand::SetAdaptiveMusic(ctrl) => {
                    if let Some(old) = self.adaptive_music.take()
                        && let Some(ref mut tx) = retire
                    {
                        let _ = tx.push(RetiredAudioResource::Adaptive(old));
                    }
                    self.adaptive_music = ctrl;
                }
                AudioCommand::SetAdaptiveMusicState(state) => {
                    self.set_adaptive_music_state(&state);
                    if let Some(ref mut tx) = retire {
                        let _ = tx.push(RetiredAudioResource::Text(state));
                    }
                }
            }
        }
    }

    /// Renders interleaved stereo samples (`[L0, R0, L1, R1, ...]`) into `out`,
    /// running per-bus DSP (biquad LP/HP + reverb), sidechain ducking, and clamping to `[-1, 1]`.
    /// Performs zero heap allocations for `frames <= MAX_CALLBACK_FRAMES` and zero disk I/O.
    pub fn render_stereo_block(&mut self, out: &mut [f32]) {
        self.render_stereo_block_with_retire(out, None);
    }

    pub(crate) fn render_stereo_block_with_retire(
        &mut self,
        out: &mut [f32],
        mut retire: Option<&mut SpscProducer<RetiredAudioResource>>,
    ) {
        out.fill(0.0);
        let frames = out.len() / 2;
        if frames == 0 {
            return;
        }
        if let Some(ref mut am) = self.adaptive_music {
            am.advance(frames, self.sample_rate);
            am.drain_pending_restarts_into(&mut self.pending_restarts_buf);
            for i in 0..self.pending_restarts_buf.len() {
                let vid = self.pending_restarts_buf[i];
                self.restart_voice_nonblocking(vid);
            }
            self.pending_restarts_buf.clear();
        }
        if self.voices.is_empty() && self.stream_voices.is_empty() {
            return;
        }

        let sample_len = frames * 2;
        for buf in &mut self.bus_bufs {
            if buf.len() < sample_len {
                buf.resize(sample_len, 0.0);
            }
            buf[..sample_len].fill(0.0);
        }

        let listener = self.listener;
        let master_effective = if self.muted { 0.0 } else { self.master_volume };
        self.finished_ids.clear();

        for (id, voice) in &mut self.voices {
            let channels = usize::from(voice.clip.channels);
            let clip_frames = voice.clip.samples.len() / channels;
            if clip_frames == 0 {
                self.finished_ids.push(*id);
                continue;
            }
            let stem_gain = self
                .adaptive_music
                .as_ref()
                .and_then(|am| am.stem_gain_for_voice(*id))
                .unwrap_or(1.0);
            let bus_gain = effective_bus_gain(&self.bus_volumes, &self.bus_muted, voice.bus);
            let (gl_raw, gr_raw) = compute_gains(1.0, bus_gain * stem_gain, voice, &listener);
            let dst = &mut self.bus_bufs[bus_idx(voice.bus)][..sample_len];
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

            let samples = &voice.clip.samples;
            let looped = voice.looped;
            let spatial = voice.spatial;
            let clip_cursor = &mut voice.clip_cursor;
            let outcome = voice.cursor.mix_block(dst, frames, gl_raw, gr_raw, || {
                if *clip_cursor >= eff_end {
                    if looped {
                        *clip_cursor = eff_start;
                    } else {
                        return StreamPull::EndOfStream;
                    }
                }
                let frame = extract_clip_frame(samples, channels, *clip_cursor, spatial);
                *clip_cursor += 1;
                StreamPull::Frame(frame)
            });

            if outcome == CursorBlockOutcome::Finished {
                self.finished_ids.push(*id);
            }
        }
        if !self.finished_ids.is_empty() {
            let mut idx = 0;
            while idx < self.finished_ids.len() {
                let id = self.finished_ids[idx];
                self.stop_with_retire(id, retire.as_deref_mut());
                idx += 1;
            }
            self.finished_ids.clear();
        }

        for (id, sv) in &mut self.stream_voices {
            if sv.prefetcher.total_frames == 0 {
                self.finished_ids.push(*id);
                continue;
            }
            let stem_gain = self
                .adaptive_music
                .as_ref()
                .and_then(|am| am.stem_gain_for_voice(*id))
                .unwrap_or(1.0);
            let bus_gain = effective_bus_gain(&self.bus_volumes, &self.bus_muted, sv.bus);
            let gain = bus_gain * sv.volume * stem_gain;
            let dst = &mut self.bus_bufs[bus_idx(sv.bus)][..sample_len];
            let prefetcher = &mut sv.prefetcher;
            let outcome = sv
                .cursor
                .mix_block(dst, frames, gain, gain, || prefetcher.pull_frame());
            match outcome {
                CursorBlockOutcome::Finished => {
                    self.finished_ids.push(*id);
                }
                CursorBlockOutcome::Underrun => {
                    self.stream_underruns.fetch_add(1, Ordering::Relaxed);
                }
                CursorBlockOutcome::Continue => {}
            }
        }
        if !self.finished_ids.is_empty() {
            let mut idx = 0;
            while idx < self.finished_ids.len() {
                let id = self.finished_ids[idx];
                self.stop_with_retire(id, retire.as_deref_mut());
                idx += 1;
            }
            self.finished_ids.clear();
        }

        // Apply per-bus DSP chain (HP -> LP -> Reverb).
        for bi in 0..ALL_BUSES.len() {
            self.bus_dsp[bi].process_buffer(&mut self.bus_bufs[bi][..sample_len]);
        }

        // Apply sidechain bus ducking multipliers.
        let mut bus_duck_gains = [1.0_f32; 5];
        for sc in &mut self.sidechains {
            let src_i = bus_idx(sc.config.source_bus);
            let tgt_i = bus_idx(sc.config.target_bus);
            let g = sc.update_gain(
                &self.bus_bufs[src_i][..sample_len],
                frames,
                self.sample_rate,
            );
            bus_duck_gains[tgt_i] *= g;
        }

        // Sum all buses into output with master volume & hard clamp.
        for (bi, buf) in self.bus_bufs.iter().enumerate() {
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

#[inline]
fn effective_bus_gain(bus_volumes: &[f32; 5], bus_muted: &[bool; 5], bus: AudioBus) -> f32 {
    if bus == AudioBus::Master {
        return 1.0;
    }
    let i = bus_idx(bus);
    if bus_muted[i] { 0.0 } else { bus_volumes[i] }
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

#[inline]
fn extract_clip_frame(
    samples: &[f32],
    channels: usize,
    frame_idx: usize,
    downmix_mono: bool,
) -> [f32; 2] {
    if channels == 1 {
        let v = samples[frame_idx];
        return [v, v];
    }
    if downmix_mono {
        let v = frame_mono(samples, channels, frame_idx);
        return [v, v];
    }
    [
        samples[frame_idx * channels],
        samples[frame_idx * channels + 1],
    ]
}

#[inline]
fn frame_mono(samples: &[f32], channels: usize, frame_idx: usize) -> f32 {
    let start = frame_idx * channels;
    let end = start + channels;
    let sum: f32 = samples[start..end].iter().copied().sum();
    sum / channels as f32
}

#[inline]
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
