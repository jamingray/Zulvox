use std::path::Path;

use crate::AudioError;

/// Decoded or synthesized interleaved floating-point audio clip in `[-1.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioClip {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl AudioClip {
    /// Downmixes the clip to a single mono channel by averaging each interleaved frame.
    pub fn to_mono(&self) -> AudioClip {
        if self.channels == 0 || self.samples.is_empty() {
            return AudioClip {
                sample_rate: self.sample_rate,
                channels: 1,
                samples: Vec::new(),
            };
        }
        if self.channels == 1 {
            return self.clone();
        }
        let ch = usize::from(self.channels);
        let mono = self
            .samples
            .chunks(ch)
            .map(|frame| {
                let sum: f32 = frame.iter().copied().filter(|s| s.is_finite()).sum();
                sum / frame.len() as f32
            })
            .collect();
        AudioClip {
            sample_rate: self.sample_rate,
            channels: 1,
            samples: mono,
        }
    }

    /// Returns clip duration in seconds.
    pub fn duration_s(&self) -> f32 {
        if self.sample_rate == 0 || self.channels == 0 {
            return 0.0;
        }
        let frames = self.samples.len() / usize::from(self.channels);
        frames as f32 / self.sample_rate as f32
    }

    /// Returns the maximum absolute sample amplitude across all channels.
    pub fn peak(&self) -> f32 {
        self.samples
            .iter()
            .copied()
            .filter(|s| s.is_finite())
            .fold(0.0_f32, |acc, s| acc.max(s.abs()))
    }

    /// Returns the root-mean-square amplitude across all samples.
    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = self
            .samples
            .iter()
            .map(|&s| {
                let v = if s.is_finite() { f64::from(s) } else { 0.0 };
                v * v
            })
            .sum();
        (sum_sq / self.samples.len() as f64).sqrt() as f32
    }
}

/// Encodes an [`AudioClip`] as a 44-byte RIFF/WAVE PCM 16-bit little-endian byte buffer.
pub fn encode_wav_pcm16(clip: &AudioClip) -> Vec<u8> {
    let channels = clip.channels.max(1);
    let sample_rate = clip.sample_rate.max(1);
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels.saturating_mul(bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(u32::from(block_align));
    let max_samples = (u32::MAX / 2) as usize;
    let sample_count = clip.samples.len().min(max_samples);
    let data_len = (sample_count * 2) as u32;
    let riff_size = 36u32.saturating_add(data_len);

    let mut out = Vec::with_capacity(44 + sample_count * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());

    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &sample in &clip.samples[..sample_count] {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = (clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    out
}

/// Decodes PCM 16-bit or IEEE float 32-bit RIFF/WAVE bytes, cleanly skipping unknown chunks.
pub fn decode_wav(bytes: &[u8]) -> Result<AudioClip, AudioError> {
    if bytes.len() < 12 {
        return Err(AudioError::InvalidWav(
            "buffer shorter than 12-byte RIFF header".into(),
        ));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioError::InvalidWav("missing RIFF/WAVE signature".into()));
    }

    let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
    let mut data_slice: Option<&[u8]> = None;
    let mut offset = 12usize;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let data_start = offset + 8;
        let data_end = data_start
            .checked_add(chunk_size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| {
                AudioError::InvalidWav(format!(
                    "chunk '{}' exceeds buffer length",
                    String::from_utf8_lossy(chunk_id)
                ))
            })?;
        let payload = &bytes[data_start..data_end];

        match chunk_id {
            b"fmt " => {
                if payload.len() < 16 {
                    return Err(AudioError::InvalidWav(
                        "fmt chunk shorter than 16 bytes".into(),
                    ));
                }
                let audio_format = u16::from_le_bytes([payload[0], payload[1]]);
                let channels = u16::from_le_bytes([payload[2], payload[3]]);
                let sample_rate =
                    u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
                if channels == 0 {
                    return Err(AudioError::InvalidWav("channel count must be >= 1".into()));
                }
                if sample_rate == 0 {
                    return Err(AudioError::InvalidWav("sample rate must be >= 1".into()));
                }
                fmt_info = Some((audio_format, channels, sample_rate, bits_per_sample));
            }
            b"data" => {
                data_slice = Some(payload);
            }
            _ => {}
        }

        let padded_end = data_end.saturating_add(chunk_size & 1);
        offset = padded_end.min(bytes.len());
    }

    let (audio_format, channels, sample_rate, bits_per_sample) =
        fmt_info.ok_or_else(|| AudioError::InvalidWav("missing fmt chunk".into()))?;
    let data = data_slice.ok_or_else(|| AudioError::InvalidWav("missing data chunk".into()))?;

    let samples = match (audio_format, bits_per_sample) {
        (1, 16) => {
            if !data.len().is_multiple_of(2) {
                return Err(AudioError::InvalidWav(
                    "PCM16 data chunk length is not a multiple of 2".into(),
                ));
            }
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b) as f32 / 32768.0)
                .collect::<Vec<f32>>()
        }
        (3, 32) => {
            if !data.len().is_multiple_of(4) {
                return Err(AudioError::InvalidWav(
                    "IEEE float32 data chunk length is not a multiple of 4".into(),
                ));
            }
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| {
                    let v = f32::from_le_bytes(*b);
                    if v.is_finite() { v } else { 0.0 }
                })
                .collect::<Vec<f32>>()
        }
        _ => {
            return Err(AudioError::UnsupportedWav(format!(
                "format={audio_format}, bits_per_sample={bits_per_sample}"
            )));
        }
    };

    if !samples.len().is_multiple_of(usize::from(channels)) {
        return Err(AudioError::InvalidWav(
            "sample count is not divisible by channel count".into(),
        ));
    }

    Ok(AudioClip {
        sample_rate,
        channels,
        samples,
    })
}

/// Reads a WAV file from disk and decodes it into an [`AudioClip`].
pub fn load_wav_file(path: &Path) -> Result<AudioClip, AudioError> {
    let bytes = std::fs::read(path)?;
    decode_wav(&bytes)
}
