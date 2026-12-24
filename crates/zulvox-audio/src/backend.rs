use std::sync::{Arc, Mutex, MutexGuard};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig};

use zulvox_contract::AudioBus;

use crate::AudioError;
use crate::adaptive::AdaptiveMusicController;
use crate::dsp::{BusDspConfig, SidechainDuckConfig};
use crate::mixer::{
    AudioEngine, AudioPlayOptions, AudioStatus, Listener, PlayRequest, SAMPLE_RATE,
};
use crate::stream::AudioStreamSource;

const CALLBACK_CHUNK_FRAMES: usize = 256;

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

/// Real-time audio output backend driven by `cpal`, pulling samples via non-blocking `try_lock()`.
pub struct CpalAudioBackend {
    engine: Arc<Mutex<AudioEngine>>,
    _stream: Mutex<cpal::Stream>,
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
        let engine = Arc::new(Mutex::new(AudioEngine::new("cpal", sample_rate)));

        let stream = match sample_format {
            SampleFormat::F32 => {
                build_stream::<f32>(&device, config, Arc::clone(&engine), channels)?
            }
            SampleFormat::I16 => {
                build_stream::<i16>(&device, config, Arc::clone(&engine), channels)?
            }
            SampleFormat::U16 => {
                build_stream::<u16>(&device, config, Arc::clone(&engine), channels)?
            }
            SampleFormat::I32 => {
                build_stream::<i32>(&device, config, Arc::clone(&engine), channels)?
            }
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
            engine,
            _stream: Mutex::new(stream),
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

fn build_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    engine: Arc<Mutex<AudioEngine>>,
    channels: usize,
) -> Result<cpal::Stream, AudioError>
where
    T: SizedSample + FromSample<f32>,
{
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| fill_output(data, &engine, channels),
            |_err| {},
            None,
        )
        .map_err(|e| AudioError::Backend(e.to_string()))
}

fn fill_output<T>(data: &mut [T], engine: &Mutex<AudioEngine>, channels: usize)
where
    T: SizedSample + FromSample<f32>,
{
    let Ok(mut eng) = engine.try_lock() else {
        for sample in data.iter_mut() {
            *sample = T::EQUILIBRIUM;
        }
        return;
    };

    let mut stereo = [0.0_f32; CALLBACK_CHUNK_FRAMES * 2];
    let total_frames = data.len() / channels;
    let mut written_frames = 0usize;

    while written_frames < total_frames {
        let chunk = (total_frames - written_frames).min(CALLBACK_CHUNK_FRAMES);
        eng.render_stereo_block(&mut stereo[..chunk * 2]);
        for f in 0..chunk {
            let l = stereo[f * 2];
            let r = stereo[f * 2 + 1];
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
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}
