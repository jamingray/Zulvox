//! Deterministic procedural synthesis presets, spatial mixer, and optional audio output for Zulvox (Milestone 4).

pub mod backend;
pub mod mixer;
pub mod synth;
pub mod wav;

pub use backend::{AudioBackend, CpalAudioBackend, NullAudioBackend};
pub use mixer::{AudioEngine, AudioStatus, Listener, PlayRequest, SAMPLE_RATE};
pub use synth::{
    SynthReport, SynthSpec, Waveform, list_presets, preset_spec, synthesize, synthesize_to_wav_file,
};
pub use wav::{AudioClip, decode_wav, encode_wav_pcm16, load_wav_file};

/// Errors produced by WAV decoding, synthesis, or audio output backends.
#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("invalid WAV data: {0}")]
    InvalidWav(String),
    #[error("unsupported WAV format: {0}")]
    UnsupportedWav(String),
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
