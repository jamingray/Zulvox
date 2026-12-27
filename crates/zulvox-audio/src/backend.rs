use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig};

use zulvox_contract::AudioBus;

use crate::AudioError;
use crate::adaptive::AdaptiveMusicController;
use crate::dsp::{BusDspConfig, SidechainDuckConfig};
use crate::mixer::{
    AudioCommand, AudioEngine, AudioPlayOptions, AudioStatus, Listener, PlayRequest,
    RetiredAudioResource, SAMPLE_RATE,
};
use crate::ring::{SpscConsumer, SpscProducer, spsc_channel};
use crate::stream::{AudioStreamSource, StreamPrefetcher, resolve_loop_frames};

const CALLBACK_CHUNK_FRAMES: usize = 256;
const COMMAND_QUEUE_CAPACITY: usize = 1024;
const RETIRE_QUEUE_CAPACITY: usize = 512;
const MAX_RECENT_LABELS: usize = 16;
const ALL_BUSES: [AudioBus; 5] = [
    AudioBus::Master,
    AudioBus::Music,
    AudioBus::Sfx,
    AudioBus::Ambient,
    AudioBus::Ui,
];

/// Thread-safe audio playback backend abstraction.
pub trait AudioBackend: Send + Sync {
    fn play(&self, req: PlayRequest) -> u64;
    fn play_with_options(&self, req: PlayRequest, opts: AudioPlayOptions) -> u64;
    fn stop(&self, id: u64) -> bool;
    fn stop_bus(&self, bus: AudioBus);
    fn stop_non_persistent(&self);
    fn restart_voice(&self, voice_id: u64);
    fn restart_adaptive_stem(&self, stem_name: &str) -> bool;
    fn set_listener(&self, listener: Listener);
    fn set_master_volume(&self, volume: f32);
    fn set_muted(&self, muted: bool);
    fn set_bus_volume(&self, bus: AudioBus, volume: f32);
    fn set_bus_muted(&self, bus: AudioBus, muted: bool);
    fn set_bus_dsp(&self, bus: AudioBus, cfg: BusDspConfig);
    fn set_sidechain_duck(&self, cfg: SidechainDuckConfig);
    fn clear_sidechain_duck(&self, target_bus: AudioBus);
    fn set_adaptive_music(&self, ctrl: Option<AdaptiveMusicController>);
    fn set_adaptive_music_state(&self, state: &str);
    fn play_stream(
        &self,
        source: AudioStreamSource,
        label: &str,
        volume: f32,
        bus: AudioBus,
    ) -> u64;
    fn play_stream_with_options(
        &self,
        source: AudioStreamSource,
        label: &str,
        volume: f32,
        bus: AudioBus,
        opts: AudioPlayOptions,
    ) -> u64;
    fn status(&self) -> AudioStatus;
}

/// Headless deterministic audio backend backed directly by [`AudioEngine`].
pub struct NullAudioBackend {
    engine: Mutex<AudioEngine>,
}

impl NullAudioBackend {
    /// Creates a new headless backend at [`SAMPLE_RATE`] Hz.
    pub fn new() -> Self {
        Self {
            engine: Mutex::new(AudioEngine::new("null", SAMPLE_RATE)),
        }
    }

    /// Renders an interleaved stereo block directly into `out`.
    pub fn render_block(&self, out: &mut [f32]) {
        lock_unpoisoned(&self.engine).render_stereo_block(out);
    }
}

impl Default for NullAudioBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioBackend for NullAudioBackend {
    fn play(&self, req: PlayRequest) -> u64 {
        lock_unpoisoned(&self.engine).play(req)
    }

    fn play_with_options(&self, req: PlayRequest, opts: AudioPlayOptions) -> u64 {
        lock_unpoisoned(&self.engine).play_with_options(req, opts)
    }

    fn stop(&self, id: u64) -> bool {
        lock_unpoisoned(&self.engine).stop(id)
    }

    fn stop_bus(&self, bus: AudioBus) {
        lock_unpoisoned(&self.engine).stop_bus(bus);
    }

    fn stop_non_persistent(&self) {
        lock_unpoisoned(&self.engine).stop_non_persistent();
    }

    fn restart_voice(&self, voice_id: u64) {
        lock_unpoisoned(&self.engine).restart_voice(voice_id);
    }

    fn restart_adaptive_stem(&self, stem_name: &str) -> bool {
        lock_unpoisoned(&self.engine).restart_adaptive_stem(stem_name)
    }

    fn set_listener(&self, listener: Listener) {
        lock_unpoisoned(&self.engine).set_listener(listener);
    }

    fn set_master_volume(&self, volume: f32) {
        lock_unpoisoned(&self.engine).set_master_volume(volume);
    }

    fn set_muted(&self, muted: bool) {
        lock_unpoisoned(&self.engine).set_muted(muted);
    }

    fn set_bus_volume(&self, bus: AudioBus, volume: f32) {
        lock_unpoisoned(&self.engine).set_bus_volume(bus, volume);
    }

    fn set_bus_muted(&self, bus: AudioBus, muted: bool) {
        lock_unpoisoned(&self.engine).set_bus_muted(bus, muted);
    }

    fn set_bus_dsp(&self, bus: AudioBus, cfg: BusDspConfig) {
        lock_unpoisoned(&self.engine).set_bus_dsp(bus, cfg);
    }

    fn set_sidechain_duck(&self, cfg: SidechainDuckConfig) {
        lock_unpoisoned(&self.engine).set_sidechain_duck(cfg);
    }

    fn clear_sidechain_duck(&self, target_bus: AudioBus) {
        lock_unpoisoned(&self.engine).clear_sidechain_duck(target_bus);
    }

    fn set_adaptive_music(&self, ctrl: Option<AdaptiveMusicController>) {
        lock_unpoisoned(&self.engine).set_adaptive_music(ctrl);
    }

    fn set_adaptive_music_state(&self, state: &str) {
        lock_unpoisoned(&self.engine).set_adaptive_music_state(state);
    }

    fn play_stream(
        &self,
        source: AudioStreamSource,
        label: &str,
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

    fn play_stream_with_options(
        &self,
        source: AudioStreamSource,
        label: &str,
        volume: f32,
        bus: AudioBus,
        opts: AudioPlayOptions,
    ) -> u64 {
        lock_unpoisoned(&self.engine).play_stream_with_options(source, label, volume, bus, opts)
    }

    fn status(&self) -> AudioStatus {
        lock_unpoisoned(&self.engine).status()
    }
}

/// Lock-free atomic telemetry shared between the audio callback and control thread.
#[derive(Debug)]
struct AudioTelemetry {
    active_voices: AtomicUsize,
    callback_underruns: Arc<AtomicU64>,
    stream_underruns: Arc<AtomicU64>,
    adaptive_seq: AtomicU64,
    adaptive_len: AtomicU8,
    adaptive_bytes: [AtomicU8; 64],
}

impl AudioTelemetry {
    fn new(callback_underruns: Arc<AtomicU64>, stream_underruns: Arc<AtomicU64>) -> Self {
        Self {
            active_voices: AtomicUsize::new(0),
            callback_underruns,
            stream_underruns,
            adaptive_seq: AtomicU64::new(0),
            adaptive_len: AtomicU8::new(u8::MAX),
            adaptive_bytes: std::array::from_fn(|_| AtomicU8::new(0)),
        }
    }

    fn set_adaptive_state(&self, state: Option<&str>) {
        // Fast path: check if unchanged without bumping seqlock.
        let cur_len = self.adaptive_len.load(Ordering::Relaxed);
        match state {
            None if cur_len == u8::MAX => return,
            Some(s) => {
                let bytes = s.as_bytes();
                let target_len = bytes.len().min(64) as u8;
                if cur_len == target_len
                    && (0..target_len as usize)
                        .all(|i| self.adaptive_bytes[i].load(Ordering::Relaxed) == bytes[i])
                {
                    return;
                }
            }
            _ => {}
        }

        let seq = self.adaptive_seq.load(Ordering::Relaxed);
        self.adaptive_seq
            .store(seq.wrapping_add(1), Ordering::Release);
        match state {
            None => {
                self.adaptive_len.store(u8::MAX, Ordering::Relaxed);
            }
            Some(s) => {
                let bytes = s.as_bytes();
                let len = bytes.len().min(64);
                for (i, &b) in bytes[..len].iter().enumerate() {
                    self.adaptive_bytes[i].store(b, Ordering::Relaxed);
                }
                self.adaptive_len.store(len as u8, Ordering::Relaxed);
            }
        }
        self.adaptive_seq
            .store(seq.wrapping_add(2), Ordering::Release);
    }

    fn adaptive_state(&self) -> Option<String> {
        for _ in 0..8 {
            let s1 = self.adaptive_seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let len = self.adaptive_len.load(Ordering::Relaxed);
            let mut buf = [0u8; 64];
            if len != u8::MAX {
                let n = (len as usize).min(64);
                for (i, slot) in buf[..n].iter_mut().enumerate() {
                    *slot = self.adaptive_bytes[i].load(Ordering::Relaxed);
                }
                let s2 = self.adaptive_seq.load(Ordering::Acquire);
                if s1 == s2 {
                    return Some(String::from_utf8_lossy(&buf[..n]).into_owned());
                }
            } else {
                let s2 = self.adaptive_seq.load(Ordering::Acquire);
                if s1 == s2 {
                    return None;
                }
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct KnownVoiceMeta {
    bus: AudioBus,
    persistent: bool,
}

#[derive(Debug)]
struct ControlState {
    backend: String,
    sample_rate: u32,
    next_voice_id: u64,
    total_played: u64,
    recent_labels: VecDeque<String>,
    master_volume: f32,
    muted: bool,
    bus_volumes: BTreeMap<AudioBus, f32>,
    bus_muted: BTreeMap<AudioBus, bool>,
    known_voices: BTreeMap<u64, KnownVoiceMeta>,
    adaptive_stems: BTreeMap<String, u64>,
    adaptive_persistent: bool,
    cmd_tx: SpscProducer<AudioCommand>,
    retire_rx: SpscConsumer<RetiredAudioResource>,
}

impl ControlState {
    fn drain_retired(&mut self) {
        while let Some(res) = self.retire_rx.pop() {
            res.drop_off_thread();
        }
    }

    fn push_label(&mut self, label: String) {
        if self.recent_labels.len() >= MAX_RECENT_LABELS {
            self.recent_labels.pop_front();
        }
        self.recent_labels.push_back(label);
    }
}

impl Drop for ControlState {
    fn drop(&mut self) {
        self.drain_retired();
    }
}

/// Control-thread handle communicating with [`LockFreeAudioCallback`] via a wait-free SPSC command ring.
#[derive(Debug)]
pub struct LockFreeAudioController {
    control: Mutex<ControlState>,
    telemetry: Arc<AudioTelemetry>,
}

/// Audio-callback-owned mixer runner that never locks mutexes, allocates on the heap, or performs disk I/O.
#[derive(Debug)]
pub struct LockFreeAudioCallback {
    engine: AudioEngine,
    cmd_rx: SpscConsumer<AudioCommand>,
    retire_tx: SpscProducer<RetiredAudioResource>,
    telemetry: Arc<AudioTelemetry>,
    stereo_scratch: [f32; CALLBACK_CHUNK_FRAMES * 2],
}

impl LockFreeAudioController {
    /// Creates a matched `(controller, callback)` pair with bounded lock-free command and retire rings.
    pub fn new_pair(
        backend_name: impl Into<String>,
        sample_rate: u32,
    ) -> (Self, LockFreeAudioCallback) {
        let name = backend_name.into();
        let sr = sample_rate.max(1);
        let engine = AudioEngine::new(name.clone(), sr);
        let (cb_under, st_under) = engine.underrun_counters();
        let telemetry = Arc::new(AudioTelemetry::new(cb_under, st_under));
        let (cmd_tx, cmd_rx) = spsc_channel(COMMAND_QUEUE_CAPACITY);
        let (retire_tx, retire_rx) = spsc_channel(RETIRE_QUEUE_CAPACITY);

        let bus_volumes = ALL_BUSES.into_iter().map(|b| (b, 1.0)).collect();
        let bus_muted = ALL_BUSES.into_iter().map(|b| (b, false)).collect();
        let controller = Self {
            control: Mutex::new(ControlState {
                backend: name,
                sample_rate: sr,
                next_voice_id: 1,
                total_played: 0,
                recent_labels: VecDeque::with_capacity(MAX_RECENT_LABELS),
                master_volume: 1.0,
                muted: false,
                bus_volumes,
                bus_muted,
                known_voices: BTreeMap::new(),
                adaptive_stems: BTreeMap::new(),
                adaptive_persistent: false,
                cmd_tx,
                retire_rx,
            }),
            telemetry: Arc::clone(&telemetry),
        };
        let callback = LockFreeAudioCallback {
            engine,
            cmd_rx,
            retire_tx,
            telemetry,
            stereo_scratch: [0.0_f32; CALLBACK_CHUNK_FRAMES * 2],
        };
        (controller, callback)
    }

    /// Drains any retired clips/streams queued by the audio callback so they are dropped on the control thread.
    pub fn reclaim_retired(&self) {
        lock_unpoisoned(&self.control).drain_retired();
    }
}

impl LockFreeAudioCallback {
    /// Drains pending commands and renders interleaved output samples without locking or allocating.
    pub fn fill_output<T>(&mut self, data: &mut [T], channels: usize)
    where
        T: SizedSample + FromSample<f32>,
    {
        if channels == 0 {
            return;
        }
        self.engine
            .drain_commands(&mut self.cmd_rx, Some(&mut self.retire_tx));

        let total_frames = data.len() / channels;
        let mut written_frames = 0usize;
        while written_frames < total_frames {
            let chunk = (total_frames - written_frames).min(CALLBACK_CHUNK_FRAMES);
            self.engine.render_stereo_block_with_retire(
                &mut self.stereo_scratch[..chunk * 2],
                Some(&mut self.retire_tx),
            );
            for f in 0..chunk {
                let l = self.stereo_scratch[f * 2];
                let r = self.stereo_scratch[f * 2 + 1];
                let base = (written_frames + f) * channels;
                if channels == 1 {
                    data[base] = T::from_sample(0.5 * (l + r));
                } else {
                    data[base] = T::from_sample(l);
                    data[base + 1] = T::from_sample(r);
                    for ch in 2..channels {
                        data[base + ch] = T::EQUILIBRIUM;
                    }
                }
            }
            written_frames += chunk;
        }

        let remainder = total_frames * channels;
        for sample in &mut data[remainder..] {
            *sample = T::EQUILIBRIUM;
        }

        self.telemetry
            .active_voices
            .store(self.engine.active_voice_count(), Ordering::Relaxed);
        self.telemetry
            .set_adaptive_state(self.engine.adaptive_music_state_name());
    }

    /// Waits on the caller thread for all active streams inside the engine to finish warmup.
    pub fn wait_for_streams_warmup(
        &mut self,
        min_frames: usize,
        timeout: std::time::Duration,
    ) -> bool {
        self.engine
            .drain_commands(&mut self.cmd_rx, Some(&mut self.retire_tx));
        self.engine.wait_for_streams_warmup(min_frames, timeout)
    }
}

impl AudioBackend for LockFreeAudioController {
    fn play(&self, req: PlayRequest) -> u64 {
        self.play_with_options(req, AudioPlayOptions::default())
    }

    fn play_with_options(&self, req: PlayRequest, opts: AudioPlayOptions) -> u64 {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let id = ctrl.next_voice_id;
        ctrl.next_voice_id = ctrl.next_voice_id.saturating_add(1);
        ctrl.total_played = ctrl.total_played.saturating_add(1);
        ctrl.push_label(req.label);

        let (loop_start_frame, loop_end_frame) = resolve_loop_frames(
            req.clip.sample_rate.max(1),
            opts.loop_start_s,
            opts.loop_end_s,
            opts.loop_start_sample,
            opts.loop_end_sample,
        );
        if !req.clip.samples.is_empty() && req.clip.channels > 0 && req.clip.sample_rate > 0 {
            ctrl.known_voices.insert(
                id,
                KnownVoiceMeta {
                    bus: opts.bus,
                    persistent: opts.persistent,
                },
            );
        }
        let _ = ctrl.cmd_tx.push(AudioCommand::Play {
            id,
            clip: req.clip,
            position: req.position,
            volume: req.volume,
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
        });
        id
    }

    fn stop(&self, id: u64) -> bool {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let existed = ctrl.known_voices.remove(&id).is_some();
        let _ = ctrl.cmd_tx.push(AudioCommand::Stop(id));
        existed
    }

    fn stop_bus(&self, bus: AudioBus) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        ctrl.known_voices.retain(|_, v| v.bus != bus);
        if bus == AudioBus::Music {
            ctrl.adaptive_stems.clear();
            ctrl.adaptive_persistent = false;
            self.telemetry.set_adaptive_state(None);
        }
        let _ = ctrl.cmd_tx.push(AudioCommand::StopBus(bus));
    }

    fn stop_non_persistent(&self) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        ctrl.known_voices.retain(|_, v| v.persistent);
        if !ctrl.adaptive_persistent {
            ctrl.adaptive_stems.clear();
            self.telemetry.set_adaptive_state(None);
        }
        let _ = ctrl.cmd_tx.push(AudioCommand::StopNonPersistent);
    }

    fn restart_voice(&self, voice_id: u64) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let _ = ctrl.cmd_tx.push(AudioCommand::RestartVoice(voice_id));
    }

    fn restart_adaptive_stem(&self, stem_name: &str) -> bool {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        if let Some(&vid) = ctrl.adaptive_stems.get(stem_name) {
            let _ = ctrl.cmd_tx.push(AudioCommand::RestartVoice(vid));
            true
        } else {
            false
        }
    }

    fn set_listener(&self, listener: Listener) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let _ = ctrl.cmd_tx.push(AudioCommand::SetListener(listener));
    }

    fn set_master_volume(&self, volume: f32) {
        self.set_bus_volume(AudioBus::Master, volume);
    }

    fn set_muted(&self, muted: bool) {
        self.set_bus_muted(AudioBus::Master, muted);
    }

    fn set_bus_volume(&self, bus: AudioBus, volume: f32) {
        let clamped = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        if bus == AudioBus::Master {
            ctrl.master_volume = clamped;
        }
        ctrl.bus_volumes.insert(bus, clamped);
        let _ = ctrl.cmd_tx.push(AudioCommand::SetBusVolume(bus, clamped));
    }

    fn set_bus_muted(&self, bus: AudioBus, muted: bool) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        if bus == AudioBus::Master {
            ctrl.muted = muted;
        }
        ctrl.bus_muted.insert(bus, muted);
        let _ = ctrl.cmd_tx.push(AudioCommand::SetBusMuted(bus, muted));
    }

    fn set_bus_dsp(&self, bus: AudioBus, cfg: BusDspConfig) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let _ = ctrl.cmd_tx.push(AudioCommand::SetBusDsp(bus, cfg));
    }

    fn set_sidechain_duck(&self, cfg: SidechainDuckConfig) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let _ = ctrl.cmd_tx.push(AudioCommand::SetSidechainDuck(cfg));
    }

    fn clear_sidechain_duck(&self, target_bus: AudioBus) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let _ = ctrl
            .cmd_tx
            .push(AudioCommand::ClearSidechainDuck(target_bus));
    }

    fn set_adaptive_music(&self, adaptive: Option<AdaptiveMusicController>) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        ctrl.adaptive_stems.clear();
        if let Some(ref am) = adaptive {
            ctrl.adaptive_persistent = am.persistent;
            for stem in &am.stems {
                ctrl.adaptive_stems.insert(stem.name.clone(), stem.voice_id);
            }
            self.telemetry
                .set_adaptive_state(Some(am.active_state.as_str()));
        } else {
            ctrl.adaptive_persistent = false;
            self.telemetry.set_adaptive_state(None);
        }
        let _ = ctrl.cmd_tx.push(AudioCommand::SetAdaptiveMusic(adaptive));
    }

    fn set_adaptive_music_state(&self, state: &str) {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let _ = ctrl
            .cmd_tx
            .push(AudioCommand::SetAdaptiveMusicState(state.to_string()));
    }

    fn play_stream(
        &self,
        source: AudioStreamSource,
        label: &str,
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

    fn play_stream_with_options(
        &self,
        mut source: AudioStreamSource,
        label: &str,
        volume: f32,
        bus: AudioBus,
        opts: AudioPlayOptions,
    ) -> u64 {
        source.set_loop_points(
            opts.loop_start_s,
            opts.loop_end_s,
            opts.loop_start_sample,
            opts.loop_end_sample,
        );
        if opts.persistent {
            source.persistent = true;
        }
        let persistent = source.persistent;
        let prefetcher = StreamPrefetcher::spawn(source);

        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        let id = ctrl.next_voice_id;
        ctrl.next_voice_id = ctrl.next_voice_id.saturating_add(1);
        ctrl.total_played = ctrl.total_played.saturating_add(1);
        ctrl.push_label(label.to_string());
        ctrl.known_voices
            .insert(id, KnownVoiceMeta { bus, persistent });
        let _ = ctrl.cmd_tx.push(AudioCommand::PlayStream {
            id,
            prefetcher,
            volume,
            bus,
        });
        id
    }

    fn status(&self) -> AudioStatus {
        let mut ctrl = lock_unpoisoned(&self.control);
        ctrl.drain_retired();
        AudioStatus {
            backend: ctrl.backend.clone(),
            sample_rate: ctrl.sample_rate,
            active_voices: self.telemetry.active_voices.load(Ordering::Relaxed),
            master_volume: ctrl.master_volume,
            muted: ctrl.muted,
            total_played: ctrl.total_played,
            recent_labels: ctrl.recent_labels.iter().cloned().collect(),
            bus_volumes: ctrl.bus_volumes.clone(),
            bus_muted: ctrl.bus_muted.clone(),
            adaptive_music_state: self.telemetry.adaptive_state(),
            callback_underruns: self.telemetry.callback_underruns.load(Ordering::Relaxed),
            stream_underruns: self.telemetry.stream_underruns.load(Ordering::Relaxed),
        }
    }
}

/// Real-time audio output backend driven by `cpal`, owning the mixer exclusively inside the
/// audio callback and communicating via wait-free SPSC queues and atomic telemetry (zero `try_lock`).
pub struct CpalAudioBackend {
    _stream: Mutex<cpal::Stream>,
    controller: LockFreeAudioController,
}

impl CpalAudioBackend {
    /// Attempts to open the system default output device and start a live audio stream.
    pub fn try_new() -> Result<Self, AudioError> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| AudioError::DeviceUnavailable("no default output device".into()))?;
        let supported_config = device
            .default_output_config()
            .map_err(|e| AudioError::DeviceUnavailable(e.to_string()))?;
        let sample_format = supported_config.sample_format();
        let sample_rate = supported_config.sample_rate();
        let channels = usize::from(supported_config.channels());
        if channels == 0 {
            return Err(AudioError::Backend(
                "output device reported 0 channels".into(),
            ));
        }
        let config: StreamConfig = supported_config.into();
        let (controller, callback) = LockFreeAudioController::new_pair("cpal", sample_rate);

        let stream = match sample_format {
            SampleFormat::F32 => build_stream::<f32>(&device, config, callback, channels)?,
            SampleFormat::I16 => build_stream::<i16>(&device, config, callback, channels)?,
            SampleFormat::U16 => build_stream::<u16>(&device, config, callback, channels)?,
            SampleFormat::I32 => build_stream::<i32>(&device, config, callback, channels)?,
            other => {
                return Err(AudioError::Backend(format!(
                    "unsupported output sample format: {other}"
                )));
            }
        };

        stream
            .play()
            .map_err(|e| AudioError::Backend(e.to_string()))?;

        Ok(Self {
            _stream: Mutex::new(stream),
            controller,
        })
    }

    /// Tries to initialize [`CpalAudioBackend`], falling back seamlessly to [`NullAudioBackend`].
    pub fn new_or_null() -> Arc<dyn AudioBackend> {
        match Self::try_new() {
            Ok(backend) => Arc::new(backend),
            Err(_) => Arc::new(NullAudioBackend::new()),
        }
    }
}

impl AudioBackend for CpalAudioBackend {
    fn play(&self, req: PlayRequest) -> u64 {
        self.controller.play(req)
    }

    fn play_with_options(&self, req: PlayRequest, opts: AudioPlayOptions) -> u64 {
        self.controller.play_with_options(req, opts)
    }

    fn stop(&self, id: u64) -> bool {
        self.controller.stop(id)
    }

    fn stop_bus(&self, bus: AudioBus) {
        self.controller.stop_bus(bus);
    }

    fn stop_non_persistent(&self) {
        self.controller.stop_non_persistent();
    }

    fn restart_voice(&self, voice_id: u64) {
        self.controller.restart_voice(voice_id);
    }

    fn restart_adaptive_stem(&self, stem_name: &str) -> bool {
        self.controller.restart_adaptive_stem(stem_name)
    }

    fn set_listener(&self, listener: Listener) {
        self.controller.set_listener(listener);
    }

    fn set_master_volume(&self, volume: f32) {
        self.controller.set_master_volume(volume);
    }

    fn set_muted(&self, muted: bool) {
        self.controller.set_muted(muted);
    }

    fn set_bus_volume(&self, bus: AudioBus, volume: f32) {
        self.controller.set_bus_volume(bus, volume);
    }

    fn set_bus_muted(&self, bus: AudioBus, muted: bool) {
        self.controller.set_bus_muted(bus, muted);
    }

    fn set_bus_dsp(&self, bus: AudioBus, cfg: BusDspConfig) {
        self.controller.set_bus_dsp(bus, cfg);
    }

    fn set_sidechain_duck(&self, cfg: SidechainDuckConfig) {
        self.controller.set_sidechain_duck(cfg);
    }

    fn clear_sidechain_duck(&self, target_bus: AudioBus) {
        self.controller.clear_sidechain_duck(target_bus);
    }

    fn set_adaptive_music(&self, ctrl: Option<AdaptiveMusicController>) {
        self.controller.set_adaptive_music(ctrl);
    }

    fn set_adaptive_music_state(&self, state: &str) {
        self.controller.set_adaptive_music_state(state);
    }

    fn play_stream(
        &self,
        source: AudioStreamSource,
        label: &str,
        volume: f32,
        bus: AudioBus,
    ) -> u64 {
        self.controller.play_stream(source, label, volume, bus)
    }

    fn play_stream_with_options(
        &self,
        source: AudioStreamSource,
        label: &str,
        volume: f32,
        bus: AudioBus,
        opts: AudioPlayOptions,
    ) -> u64 {
        self.controller
            .play_stream_with_options(source, label, volume, bus, opts)
    }

    fn status(&self) -> AudioStatus {
        self.controller.status()
    }
}

fn build_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    mut callback: LockFreeAudioCallback,
    channels: usize,
) -> Result<cpal::Stream, AudioError>
where
    T: SizedSample + FromSample<f32>,
{
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| callback.fill_output(data, channels),
            |_err| {},
            None,
        )
        .map_err(|e| AudioError::Backend(e.to_string()))
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}
