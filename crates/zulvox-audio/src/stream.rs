//! Chunked PCM16 WAV disk streaming reader (`v2.5.0`) so long music tracks play
//! without loading the entire waveform into memory at once.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::AudioError;

/// Streaming audio source supporting fixed-window chunked reads, sample-accurate looping,
/// persistence, and frame seeking.
#[derive(Debug)]
pub struct AudioStreamSource {
    pub path: PathBuf,
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: u64,
    pub looped: bool,
    pub loop_start_frame: u64,
    pub loop_end_frame: Option<u64>,
    pub persistent: bool,
    data_offset: u64,
    bits_per_sample: u16,
    file: File,
    cursor_frame: u64,
}

impl AudioStreamSource {
    /// Opens a PCM16 WAV file for chunked streaming from disk.
    pub fn open_wav(path: impl AsRef<Path>, looped: bool) -> Result<Self, AudioError> {
        let path_buf = path.as_ref().to_path_buf();
        let mut file = File::open(&path_buf)?;
        let mut hdr = [0u8; 12];
        file.read_exact(&mut hdr)
            .map_err(|e| AudioError::InvalidWav(format!("short RIFF header: {e}")))?;
        if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" {
            return Err(AudioError::InvalidWav(
                "missing RIFF/WAVE signature for streaming".to_string(),
            ));
        }

        let mut sample_rate = 0u32;
        let mut channels = 0u16;
        let mut bits_per_sample = 0u16;
        let mut audio_format = 0u16;
        let mut data_offset = 0u64;
        let mut data_len = 0u64;

        loop {
            let mut ch_hdr = [0u8; 8];
            if file.read_exact(&mut ch_hdr).is_err() {
                break;
            }
            let chunk_id = &ch_hdr[0..4];
            let chunk_len = u32::from_le_bytes([ch_hdr[4], ch_hdr[5], ch_hdr[6], ch_hdr[7]]) as u64;
            let pos = file.stream_position()?;
            if chunk_id == b"fmt " && chunk_len >= 16 {
                let mut fmt = [0u8; 16];
                file.read_exact(&mut fmt)?;
                audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
                channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
                bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
                file.seek(SeekFrom::Start(pos + chunk_len + (chunk_len & 1)))?;
            } else if chunk_id == b"data" {
                data_offset = pos;
                data_len = chunk_len;
                break;
            } else {
                file.seek(SeekFrom::Start(pos + chunk_len + (chunk_len & 1)))?;
            }
        }

        if audio_format != 1 || bits_per_sample != 16 || channels == 0 || sample_rate == 0 {
            return Err(AudioError::UnsupportedWav(format!(
                "streaming requires PCM16 WAV (got format={audio_format}, bits={bits_per_sample}, ch={channels}, sr={sample_rate})"
            )));
        }
        let frame_bytes = u64::from(channels) * 2;
        let total_frames = data_len / frame_bytes;
        file.seek(SeekFrom::Start(data_offset))?;

        Ok(Self {
            path: path_buf,
            sample_rate,
            channels,
            total_frames,
            looped,
            loop_start_frame: 0,
            loop_end_frame: None,
            persistent: false,
            data_offset,
            bits_per_sample,
            file,
            cursor_frame: 0,
        })
    }

    pub fn cursor_frame(&self) -> u64 {
        self.cursor_frame
    }

    /// Configures loop start/end points using this stream's own `sample_rate`.
    /// Explicit sample counts take precedence over seconds when both are provided.
    pub fn set_loop_points(
        &mut self,
        loop_start_s: Option<f32>,
        loop_end_s: Option<f32>,
        loop_start_sample: Option<u64>,
        loop_end_sample: Option<u64>,
    ) {
        let (start, end) = resolve_loop_frames(
            self.sample_rate,
            loop_start_s,
            loop_end_s,
            loop_start_sample,
            loop_end_sample,
        );
        if loop_start_sample.is_some() || loop_start_s.is_some() {
            self.loop_start_frame = start;
        }
        if loop_end_sample.is_some() || loop_end_s.is_some() {
            self.loop_end_frame = end;
        }
    }

    pub fn effective_loop_bounds(&self) -> (u64, u64) {
        if self.total_frames == 0 {
            return (0, 0);
        }
        let eff_end = self
            .loop_end_frame
            .unwrap_or(self.total_frames)
            .min(self.total_frames)
            .max(1);
        let eff_start = self.loop_start_frame.min(eff_end.saturating_sub(1));
        (eff_start, eff_end)
    }

    pub fn seek_frame(&mut self, frame: u64) -> Result<(), AudioError> {
        let clamped = frame.min(self.total_frames);
        let byte_off = self.data_offset + clamped * u64::from(self.channels) * 2;
        self.file.seek(SeekFrom::Start(byte_off))?;
        self.cursor_frame = clamped;
        Ok(())
    }

    /// Reads up to `frames` stereo interleaved frames into `out` (`len == frames * 2`),
    /// returning the number of frames produced.
    pub fn read_stereo_frames(&mut self, out: &mut [f32]) -> usize {
        let req_frames = out.len() / 2;
        if req_frames == 0 || self.total_frames == 0 || self.bits_per_sample != 16 {
            return 0;
        }
        let ch = usize::from(self.channels);
        let mut produced = 0usize;
        let mut byte_buf = vec![0u8; req_frames.min(1024) * ch * 2];

        let (eff_start, eff_end) = if self.looped {
            self.effective_loop_bounds()
        } else {
            (0, self.total_frames)
        };

        while produced < req_frames {
            if self.cursor_frame >= eff_end {
                if self.looped {
                    if self.seek_frame(eff_start).is_err() {
                        break;
                    }
                } else {
                    break;
                }
            }
            let remain_file = (eff_end - self.cursor_frame) as usize;
            let take = (req_frames - produced).min(1024).min(remain_file);
            let want_bytes = take * ch * 2;
            let slice = &mut byte_buf[..want_bytes];
            if self.file.read_exact(slice).is_err() {
                break;
            }
            for f in 0..take {
                let base = f * ch * 2;
                let s0 = i16::from_le_bytes([slice[base], slice[base + 1]]) as f32 / 32768.0;
                let s1 = if ch >= 2 {
                    i16::from_le_bytes([slice[base + 2], slice[base + 3]]) as f32 / 32768.0
                } else {
                    s0
                };
                out[(produced + f) * 2] = s0;
                out[(produced + f) * 2 + 1] = s1;
            }
            self.cursor_frame += take as u64;
            produced += take;
        }
        produced
    }
}

/// Converts loop point seconds/samples into frame indices using `sample_rate`.
/// Explicit sample indices take precedence over seconds.
pub(crate) fn resolve_loop_frames(
    sample_rate: u32,
    loop_start_s: Option<f32>,
    loop_end_s: Option<f32>,
    loop_start_sample: Option<u64>,
    loop_end_sample: Option<u64>,
) -> (u64, Option<u64>) {
    let sr = sample_rate.max(1) as f32;
    let start = if let Some(s) = loop_start_sample {
        s
    } else if let Some(sec) = loop_start_s {
        if sec.is_finite() && sec > 0.0 {
            (sec * sr).round() as u64
        } else {
            0
        }
    } else {
        0
    };
    let end = if let Some(e) = loop_end_sample {
        Some(e)
    } else if let Some(sec) = loop_end_s {
        if sec.is_finite() && sec > 0.0 {
            Some((sec * sr).round() as u64)
        } else {
            None
        }
    } else {
        None
    };
    (start, end)
}
