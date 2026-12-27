//! Chunked PCM16 WAV disk streaming reader (`v2.5.0`) and background prefetch worker (`A3`)
//! so long music tracks stream via a bounded wait-free ring buffer without callback disk I/O.

use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

use crate::AudioError;
use crate::ring::{RingStereoFrame, SpscConsumer, SpscProducer, spsc_channel};

/// Default capacity (in source stereo frames) of each stream's wait-free prefetch ring buffer.
pub const DEFAULT_STREAM_RING_FRAMES: usize = 16_384;
const PREFILL_SYNC_FRAMES: usize = 4_096;
const WORKER_CHUNK_FRAMES: usize = 512;
const STREAM_SCRATCH_FRAMES: usize = 1_024;

/// Trait for seekable byte sources backing [`AudioStreamSource`].
pub trait StreamReadSeek: Read + Seek + Send + fmt::Debug {}
impl<T: Read + Seek + Send + fmt::Debug> StreamReadSeek for T {}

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
    reader: Box<dyn StreamReadSeek>,
    cursor_frame: u64,
    scratch_bytes: Vec<u8>,
    ring_capacity_frames: usize,
    read_delay: Option<Duration>,
    io_ops_count: Arc<AtomicU64>,
}

impl AudioStreamSource {
    /// Opens a PCM16 WAV file for chunked streaming from disk.
    pub fn open_wav(path: impl AsRef<Path>, looped: bool) -> Result<Self, AudioError> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        Self::open_pcm16_reader(file, path_buf, looped)
    }

    /// Opens a PCM16 WAV stream from any seekable reader (useful for custom/instrumented readers).
    pub fn open_pcm16_reader<R: StreamReadSeek + 'static>(
        mut reader: R,
        label_path: impl AsRef<Path>,
        looped: bool,
    ) -> Result<Self, AudioError> {
        let path_buf = label_path.as_ref().to_path_buf();
        let mut hdr = [0u8; 12];
        reader
            .read_exact(&mut hdr)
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
            if reader.read_exact(&mut ch_hdr).is_err() {
                break;
            }
            let chunk_id = &ch_hdr[0..4];
            let chunk_len = u32::from_le_bytes([ch_hdr[4], ch_hdr[5], ch_hdr[6], ch_hdr[7]]) as u64;
            let pos = reader.stream_position()?;
            if chunk_id == b"fmt " && chunk_len >= 16 {
                let mut fmt = [0u8; 16];
                reader.read_exact(&mut fmt)?;
                audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
                channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
                bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
                reader.seek(SeekFrom::Start(pos + chunk_len + (chunk_len & 1)))?;
            } else if chunk_id == b"data" {
                data_offset = pos;
                data_len = chunk_len;
                break;
            } else {
                reader.seek(SeekFrom::Start(pos + chunk_len + (chunk_len & 1)))?;
            }
        }

        if audio_format != 1 || bits_per_sample != 16 || channels == 0 || sample_rate == 0 {
            return Err(AudioError::UnsupportedWav(format!(
                "streaming requires PCM16 WAV (got format={audio_format}, bits={bits_per_sample}, ch={channels}, sr={sample_rate})"
            )));
        }
        let frame_bytes = u64::from(channels) * 2;
        let total_frames = data_len / frame_bytes;
        reader.seek(SeekFrom::Start(data_offset))?;

        let scratch_len = STREAM_SCRATCH_FRAMES * usize::from(channels) * 2;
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
            reader: Box::new(reader),
            cursor_frame: 0,
            scratch_bytes: vec![0u8; scratch_len],
            ring_capacity_frames: DEFAULT_STREAM_RING_FRAMES,
            read_delay: None,
            io_ops_count: Arc::new(AtomicU64::new(0)),
        })
    }

    pub fn cursor_frame(&self) -> u64 {
        self.cursor_frame
    }

    /// Configures the ring buffer capacity (in source stereo frames) used when this stream
    /// is started on [`crate::AudioEngine::play_stream_with_options`].
    pub fn set_ring_capacity_frames(&mut self, frames: usize) {
        self.ring_capacity_frames = frames.max(16);
    }

    /// Configures an optional simulated read delay per chunk (for slow-disk underrun testing).
    pub fn set_read_delay(&mut self, delay: Option<Duration>) {
        self.read_delay = delay;
    }

    /// Returns a shared counter incremented on each underlying read/seek operation.
    pub fn io_ops_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.io_ops_count)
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
        self.io_ops_count.fetch_add(1, Ordering::Relaxed);
        self.reader.seek(SeekFrom::Start(byte_off))?;
        self.cursor_frame = clamped;
        Ok(())
    }

    /// Reads up to `frames` stereo interleaved frames into `out` (`len == frames * 2`),
    /// returning the number of frames produced without heap allocation.
    pub fn read_stereo_frames(&mut self, out: &mut [f32]) -> usize {
        let req_frames = out.len() / 2;
        if req_frames == 0 || self.total_frames == 0 || self.bits_per_sample != 16 {
            return 0;
        }
        let ch = usize::from(self.channels);
        let needed_scratch = STREAM_SCRATCH_FRAMES * ch * 2;
        if self.scratch_bytes.len() < needed_scratch {
            self.scratch_bytes.resize(needed_scratch, 0);
        }

        let mut produced = 0usize;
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
            let take = (req_frames - produced)
                .min(STREAM_SCRATCH_FRAMES)
                .min(remain_file);
            let want_bytes = take * ch * 2;
            if let Some(delay) = self.read_delay {
                thread::sleep(delay);
            }
            self.io_ops_count.fetch_add(1, Ordering::Relaxed);
            let slice = &mut self.scratch_bytes[..want_bytes];
            if self.reader.read_exact(slice).is_err() {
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

/// Result of pulling one decoded stereo frame from a stream ring buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum StreamPull {
    Frame([f32; 2]),
    EndOfStream,
    Underrun,
}

#[derive(Debug)]
struct StreamShared {
    stop_flag: AtomicBool,
    eof_reached: AtomicBool,
    seek_req_epoch: AtomicU64,
    seek_req_frame: AtomicU64,
    worker_epoch: AtomicU64,
    buffered_frames: AtomicU64,
}

/// Background-decoded streaming handle consumed lock-free by the audio mixer.
#[derive(Debug)]
pub(crate) struct StreamPrefetcher {
    pub sample_rate: u32,
    pub persistent: bool,
    pub total_frames: u64,
    loop_bounds: (u64, u64),
    consumer: SpscConsumer<RingStereoFrame>,
    shared: Arc<StreamShared>,
    consumer_epoch: u64,
    low_watermark_unparked: bool,
    worker_thread: Thread,
    worker_join: Option<JoinHandle<()>>,
}

impl StreamPrefetcher {
    /// Spawns a background decode/prefetch worker feeding `source` into a bounded SPSC ring.
    pub fn spawn(mut source: AudioStreamSource) -> Self {
        let ring_cap = source.ring_capacity_frames.max(16);
        let sample_rate = source.sample_rate;
        let looped = source.looped;
        let persistent = source.persistent;
        let total_frames = source.total_frames;
        let loop_bounds = source.effective_loop_bounds();

        let (mut prod, cons) = spsc_channel::<RingStereoFrame>(ring_cap);
        let shared = Arc::new(StreamShared {
            stop_flag: AtomicBool::new(false),
            eof_reached: AtomicBool::new(false),
            seek_req_epoch: AtomicU64::new(0),
            seek_req_frame: AtomicU64::new(0),
            worker_epoch: AtomicU64::new(0),
            buffered_frames: AtomicU64::new(0),
        });

        // Synchronously prefill an initial window on the control thread when not simulating slow I/O,
        // so immediate post-open renders do not see startup underruns while keeping all I/O off the callback.
        if source.read_delay.is_none() && total_frames > 0 {
            let target_prefill = ring_cap.min(PREFILL_SYNC_FRAMES);
            let mut f32_buf = [0.0_f32; WORKER_CHUNK_FRAMES * 2];
            let mut frame_buf = [RingStereoFrame {
                left: 0.0,
                right: 0.0,
                epoch: 0,
            }; WORKER_CHUNK_FRAMES];
            let mut filled = 0usize;
            while filled < target_prefill {
                let want = (target_prefill - filled).min(WORKER_CHUNK_FRAMES);
                let got = source.read_stereo_frames(&mut f32_buf[..want * 2]);
                if got == 0 {
                    if !looped {
                        shared.eof_reached.store(true, Ordering::Release);
                    }
                    break;
                }
                for i in 0..got {
                    frame_buf[i] = RingStereoFrame {
                        left: f32_buf[i * 2],
                        right: f32_buf[i * 2 + 1],
                        epoch: 0,
                    };
                }
                let pushed = prod.push_slice(&frame_buf[..got]);
                filled += pushed;
                if !looped && got < want {
                    shared.eof_reached.store(true, Ordering::Release);
                    break;
                }
            }
            shared
                .buffered_frames
                .store(filled as u64, Ordering::Release);
        } else if total_frames == 0 {
            shared.eof_reached.store(true, Ordering::Release);
        }

        let shared_worker = Arc::clone(&shared);
        let join = thread::Builder::new()
            .name("zulvox-audio-stream".to_string())
            .spawn(move || {
                worker_loop(source, prod, shared_worker);
            })
            .expect("spawn audio stream worker");
        let worker_thread = join.thread().clone();

        Self {
            sample_rate,
            persistent,
            total_frames,
            loop_bounds,
            consumer: cons,
            shared,
            consumer_epoch: 0,
            low_watermark_unparked: false,
            worker_thread,
            worker_join: Some(join),
        }
    }

    pub fn loop_start_frame(&self) -> u64 {
        if self.total_frames == 0 {
            0
        } else {
            self.loop_bounds.0
        }
    }

    /// Pulls the next stereo source frame for the active epoch without blocking or allocating.
    #[inline]
    pub fn pull_frame(&mut self) -> StreamPull {
        let cap = self.consumer.capacity();
        loop {
            if let Some(rf) = self.consumer.pop() {
                if rf.epoch < self.consumer_epoch {
                    continue;
                }
                let avail = self.consumer.available_read();
                if avail <= cap / 2 {
                    if !self.low_watermark_unparked {
                        self.low_watermark_unparked = true;
                        self.worker_thread.unpark();
                    }
                } else if avail >= (cap * 3) / 4 {
                    self.low_watermark_unparked = false;
                }
                return StreamPull::Frame([rf.left, rf.right]);
            }
            let w_epoch = self.shared.worker_epoch.load(Ordering::Acquire);
            if w_epoch == self.consumer_epoch && self.shared.eof_reached.load(Ordering::Acquire) {
                // Re-check ring after observing eof_reached (worker writes frames before setting EOF).
                while let Some(rf) = self.consumer.pop() {
                    if rf.epoch < self.consumer_epoch {
                        continue;
                    }
                    return StreamPull::Frame([rf.left, rf.right]);
                }
                return StreamPull::EndOfStream;
            }
            self.low_watermark_unparked = true;
            self.worker_thread.unpark();
            return StreamPull::Underrun;
        }
    }

    /// Requests a non-blocking seek on the background worker thread.
    pub fn seek_nonblocking(&mut self, frame: u64) {
        self.consumer_epoch = self.consumer_epoch.saturating_add(1);
        self.shared.seek_req_frame.store(frame, Ordering::Release);
        self.shared
            .seek_req_epoch
            .store(self.consumer_epoch, Ordering::Release);
        self.worker_thread.unpark();
    }

    /// Requests a seek and waits briefly (for synchronous non-callback test/NullBackend callers)
    /// until the worker acknowledges the seek and provides new-epoch data or EOF.
    pub fn seek_blocking(&mut self, frame: u64) {
        self.seek_nonblocking(frame);
        let target_epoch = self.consumer_epoch;
        let deadline = std::time::Instant::now() + Duration::from_millis(250);
        loop {
            // Drain stale frames from previous epochs so a full ring cannot block the worker.
            while let Some(peeked) = self.consumer.peek() {
                if peeked.epoch < target_epoch {
                    let _ = self.consumer.pop();
                } else {
                    break;
                }
            }
            let w_epoch = self.shared.worker_epoch.load(Ordering::Acquire);
            if w_epoch >= target_epoch {
                let has_frame = self
                    .consumer
                    .peek()
                    .is_some_and(|rf| rf.epoch >= target_epoch);
                if has_frame || self.shared.eof_reached.load(Ordering::Acquire) {
                    break;
                }
            }
            if std::time::Instant::now() >= deadline {
                break;
            }
            self.worker_thread.unpark();
            thread::yield_now();
        }
    }

    /// Blocks on the control thread until at least `min_frames` are buffered in the ring
    /// or EOF is reached (intended for test warmup before zero-I/O assertions).
    pub fn wait_for_warmup(&self, min_frames: usize, timeout: Duration) -> bool {
        let target = min_frames.min(self.consumer.capacity());
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if self.consumer.available_read() >= target
                || self.shared.eof_reached.load(Ordering::Acquire)
            {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            self.worker_thread.unpark();
            thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for StreamPrefetcher {
    fn drop(&mut self) {
        self.shared.stop_flag.store(true, Ordering::Release);
        self.worker_thread.unpark();
        if let Some(join) = self.worker_join.take() {
            let _ = join.join();
        }
    }
}

fn worker_loop(
    mut source: AudioStreamSource,
    mut prod: SpscProducer<RingStereoFrame>,
    shared: Arc<StreamShared>,
) {
    let mut f32_buf = vec![0.0_f32; WORKER_CHUNK_FRAMES * 2];
    let mut frame_buf = vec![
        RingStereoFrame {
            left: 0.0,
            right: 0.0,
            epoch: 0,
        };
        WORKER_CHUNK_FRAMES
    ];
    let mut cur_epoch = 0u64;

    while !shared.stop_flag.load(Ordering::Acquire) {
        let req_epoch = shared.seek_req_epoch.load(Ordering::Acquire);
        if req_epoch != cur_epoch {
            let target_frame = shared.seek_req_frame.load(Ordering::Acquire);
            let _ = source.seek_frame(target_frame);
            shared.eof_reached.store(false, Ordering::Release);
            cur_epoch = req_epoch;
            shared.worker_epoch.store(cur_epoch, Ordering::Release);
        }

        if shared.eof_reached.load(Ordering::Acquire) {
            thread::park_timeout(Duration::from_millis(5));
            continue;
        }

        let avail = prod.available_write();
        if avail == 0 {
            thread::park_timeout(Duration::from_millis(2));
            continue;
        }

        let want = avail.min(WORKER_CHUNK_FRAMES);
        let got = source.read_stereo_frames(&mut f32_buf[..want * 2]);
        if got == 0 {
            shared.eof_reached.store(true, Ordering::Release);
            thread::park_timeout(Duration::from_millis(5));
            continue;
        }

        for i in 0..got {
            frame_buf[i] = RingStereoFrame {
                left: f32_buf[i * 2],
                right: f32_buf[i * 2 + 1],
                epoch: cur_epoch,
            };
        }

        // Push all `got` frames (space `avail >= got` was verified above, and only we push).
        let mut pushed_total = 0usize;
        while pushed_total < got && !shared.stop_flag.load(Ordering::Acquire) {
            if shared.seek_req_epoch.load(Ordering::Acquire) != cur_epoch {
                break;
            }
            let n = prod.push_slice(&frame_buf[pushed_total..got]);
            pushed_total += n;
            if pushed_total < got {
                thread::park_timeout(Duration::from_millis(1));
            }
        }
        shared
            .buffered_frames
            .fetch_add(pushed_total as u64, Ordering::Relaxed);

        if !source.looped && got < want {
            shared.eof_reached.store(true, Ordering::Release);
        }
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
