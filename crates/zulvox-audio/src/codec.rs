use std::io::{Cursor, ErrorKind};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::AudioError;
use crate::wav::{AudioClip, decode_wav};

/// Supported encoded audio container/codec formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    Wav,
    Ogg,
    Mp3,
}

impl AudioFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Ogg => "ogg",
            Self::Mp3 => "mp3",
        }
    }
}

/// Decoded audio inspection report returned by `inspect_audio_file` and CLI/import tools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioInfo {
    pub format: AudioFormat,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: usize,
    pub duration_s: f32,
    pub peak: f32,
    pub rms: f32,
    pub sha256: String,
}

/// Returns `true` when `path` has a supported audio extension (`.wav`, `.ogg`, `.oga`, `.mp3`).
pub fn is_supported_audio_extension(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".wav")
        || lower.ends_with(".ogg")
        || lower.ends_with(".oga")
        || lower.ends_with(".mp3")
}

/// Detects audio format from magic bytes first, falling back to an optional file extension hint.
pub fn detect_audio_format(bytes: &[u8], hint_ext: Option<&str>) -> Option<AudioFormat> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Some(AudioFormat::Wav);
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        return Some(AudioFormat::Ogg);
    }
    if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
        return Some(AudioFormat::Mp3);
    }
    if bytes.len() >= 2
        && bytes[0] == 0xFF
        && (bytes[1] & 0xE0) == 0xE0
        && ((bytes[1] >> 1) & 0x03) != 0x01
    {
        return Some(AudioFormat::Mp3);
    }
    let ext = hint_ext?
        .trim()
        .trim_start_matches('.')
        .to_ascii_lowercase();
    match ext.as_str() {
        "wav" => Some(AudioFormat::Wav),
        "ogg" | "oga" => Some(AudioFormat::Ogg),
        "mp3" => Some(AudioFormat::Mp3),
        _ => None,
    }
}

fn decode_symphonia(
    bytes: &[u8],
    ext_hint: &'static str,
    fmt_label: &'static str,
) -> Result<AudioClip, AudioError> {
    if bytes.is_empty() {
        return Err(AudioError::InvalidAudio {
            format: fmt_label,
            message: "empty audio buffer".into(),
        });
    }

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    hint.with_extension(ext_hint);

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| AudioError::InvalidAudio {
            format: fmt_label,
            message: format!("failed to probe stream: {e}"),
        })?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .filter(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .or_else(|| {
            format
                .tracks()
                .iter()
                .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        })
        .ok_or_else(|| AudioError::InvalidAudio {
            format: fmt_label,
            message: "no decodable audio track found".into(),
        })?;
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| AudioError::InvalidAudio {
            format: fmt_label,
            message: format!("failed to create decoder: {e}"),
        })?;

    let mut samples: Vec<f32> = Vec::new();
    let mut sample_rate: u32 = track.codec_params.sample_rate.unwrap_or(0);
    let mut channels: u16 = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(0);
    let mut last_decode_err: Option<String> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                break;
            }
            Err(e) => {
                if samples.is_empty() {
                    return Err(AudioError::InvalidAudio {
                        format: fmt_label,
                        message: format!("failed reading packet: {e}"),
                    });
                }
                break;
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                if spec.rate > 0 {
                    sample_rate = spec.rate;
                }
                let ch_count = spec.channels.count() as u16;
                if ch_count > 0 {
                    channels = ch_count;
                }
                let mut sample_buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                sample_buf.copy_interleaved_ref(decoded);
                samples.extend(sample_buf.samples().iter().map(|&s| {
                    if s.is_finite() {
                        s.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                }));
            }
            Err(SymphoniaError::DecodeError(msg)) => {
                last_decode_err = Some(msg.to_string());
                continue;
            }
            Err(SymphoniaError::IoError(e)) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => {
                return Err(AudioError::InvalidAudio {
                    format: fmt_label,
                    message: format!("decode failed: {e}"),
                });
            }
        }
    }

    if samples.is_empty() || sample_rate == 0 || channels == 0 {
        let detail = last_decode_err.unwrap_or_else(|| "decoded audio stream is empty".into());
        return Err(AudioError::InvalidAudio {
            format: fmt_label,
            message: detail,
        });
    }

    Ok(AudioClip {
        sample_rate,
        channels,
        samples,
    })
}

/// Decodes Ogg Vorbis audio bytes into an interleaved floating-point [`AudioClip`].
pub fn decode_ogg(bytes: &[u8]) -> Result<AudioClip, AudioError> {
    decode_symphonia(bytes, "ogg", "ogg")
}

/// Decodes MPEG Layer III (`.mp3`) audio bytes into an interleaved floating-point [`AudioClip`].
pub fn decode_mp3(bytes: &[u8]) -> Result<AudioClip, AudioError> {
    decode_symphonia(bytes, "mp3", "mp3")
}

/// Decodes WAV, Ogg Vorbis, or MP3 bytes into an [`AudioClip`], auto-detecting format.
pub fn decode_audio(bytes: &[u8], hint_ext: Option<&str>) -> Result<AudioClip, AudioError> {
    let format = detect_audio_format(bytes, hint_ext).ok_or_else(|| {
        AudioError::UnsupportedFormat(
            hint_ext
                .map(|e| format!("unsupported audio format '.{e}'"))
                .unwrap_or_else(|| "unrecognized audio container header".into()),
        )
    })?;
    match format {
        AudioFormat::Wav => decode_wav(bytes),
        AudioFormat::Ogg => decode_ogg(bytes),
        AudioFormat::Mp3 => decode_mp3(bytes),
    }
}

/// Reads an audio file (`.wav`, `.ogg`, `.oga`, `.mp3`) from disk and decodes it.
pub fn load_audio_file(path: &Path) -> Result<AudioClip, AudioError> {
    let bytes = std::fs::read(path)?;
    let ext = path.extension().and_then(|e| e.to_str());
    decode_audio(&bytes, ext)
}

/// Reads and decodes an audio file, returning container and signal summary metrics.
pub fn inspect_audio_file(path: &Path) -> Result<AudioInfo, AudioError> {
    let bytes = std::fs::read(path)?;
    let ext = path.extension().and_then(|e| e.to_str());
    let format = detect_audio_format(&bytes, ext).ok_or_else(|| {
        AudioError::UnsupportedFormat(format!("unsupported audio file '{}'", path.display()))
    })?;
    let clip = match format {
        AudioFormat::Wav => decode_wav(&bytes)?,
        AudioFormat::Ogg => decode_ogg(&bytes)?,
        AudioFormat::Mp3 => decode_mp3(&bytes)?,
    };
    let frames = if clip.channels > 0 {
        clip.samples.len() / usize::from(clip.channels)
    } else {
        0
    };
    Ok(AudioInfo {
        format,
        sample_rate: clip.sample_rate,
        channels: clip.channels,
        frames,
        duration_s: clip.duration_s(),
        peak: clip.peak(),
        rms: clip.rms(),
        sha256: hex::encode(Sha256::digest(&bytes)),
    })
}
