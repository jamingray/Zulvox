//! Chunked PCM16 WAV disk streaming reader (`v2.5.0`) so long music tracks play
//! without loading the entire waveform into memory at once.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::AudioError;

/// Streaming audio source supporting fixed-window chunked reads, looping, and frame seeking.
#[derive(Debug)]
pub struct AudioStreamSource {
    pub path: PathBuf,
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: u64,
    pub looped: bool,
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
            data_offset,
            bits_per_sample,
            file,
            cursor_frame: 0,
        })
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

        while produced < req_frames {
            if self.cursor_frame >= self.total_frames {
                if self.looped {
                    if self.seek_frame(0).is_err() {
                        break;
                    }
                } else {
                    break;
                }
            }
            let remain_file = (self.total_frames - self.cursor_frame) as usize;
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
