//! Deterministic procedural synthesis presets, spatial mixer, and optional audio output for Zulvox (Milestone 4).

pub mod adaptive;
pub mod backend;
pub mod codec;
pub mod dsp;
pub mod mixer;
pub mod ring;
pub mod stream;
pub mod synth;
pub mod wav;

pub use adaptive::{AdaptiveMusicController, AdaptiveStemState};
pub use backend::{
    AudioBackend, CpalAudioBackend, LockFreeAudioCallback, LockFreeAudioController,
    NullAudioBackend,
};
pub use codec::{
    AudioFormat, AudioInfo, decode_audio, decode_mp3, decode_ogg, detect_audio_format,
    inspect_audio_file, is_supported_audio_extension, load_audio_file,
};
pub use dsp::{BusDspConfig, SidechainDuckConfig, StereoBiquad, StereoReverb};
pub use mixer::{
    AudioEngine, AudioPlayOptions, AudioStatus, Listener, MAX_CALLBACK_FRAMES, PlayRequest,
    SAMPLE_RATE, compute_spatial_attenuation,
};
pub use ring::{RingStereoFrame, SpscConsumer, SpscProducer, spsc_channel};
pub use stream::{AudioStreamSource, DEFAULT_STREAM_RING_FRAMES, StreamReadSeek};
pub use synth::{
    SynthReport, SynthSpec, Waveform, list_presets, preset_spec, synthesize, synthesize_to_wav_file,
};
pub use wav::{AudioClip, decode_wav, encode_wav_pcm16, load_wav_file};
pub use zulvox_contract::{AdaptiveStemSyncMode, AudioAttenuation, AudioBus, ReverbPreset};

/// Errors produced by WAV decoding, synthesis, or audio output backends.
#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("invalid WAV data: {0}")]
    InvalidWav(String),
    #[error("unsupported WAV format: {0}")]
    UnsupportedWav(String),
    #[error("invalid {format} audio data: {message}")]
    InvalidAudio {
        format: &'static str,
        message: String,
    },
    #[error("unsupported audio format: {0}")]
    UnsupportedFormat(String),
    #[error("unknown synth preset: {0}")]
    UnknownPreset(String),
    #[error("invalid synth spec: {0}")]
    InvalidSpec(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("audio device unavailable: {0}")]
    DeviceUnavailable(String),
    #[error("audio backend error: {0}")]
    Backend(String),
}
