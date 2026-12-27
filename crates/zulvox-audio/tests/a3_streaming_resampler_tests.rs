use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, ThreadId};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use zulvox_audio::{
    AdaptiveMusicController, AdaptiveStemState, AdaptiveStemSyncMode, AudioBackend, AudioBus,
    AudioClip, AudioEngine, AudioPlayOptions, AudioStreamSource, BusDspConfig, Listener,
    LockFreeAudioController, PlayRequest, ReverbPreset, RingStereoFrame, SidechainDuckConfig,
    decode_wav, encode_wav_pcm16, spsc_channel,
};

// ---------------------------------------------------------------------------
// Thread-scoped global allocator counter for zero-allocation callback proof
// ---------------------------------------------------------------------------

struct CountingAllocator;

thread_local! {
    static COUNT_CALLBACK_THREAD: Cell<bool> = const { Cell::new(false) };
}

static CB_ALLOCS: AtomicUsize = AtomicUsize::new(0);
static CB_DEALLOCS: AtomicUsize = AtomicUsize::new(0);
static CB_REALLOCS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_CALLBACK_THREAD.with(|c| c.get()) {
            CB_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNT_CALLBACK_THREAD.with(|c| c.get()) {
            CB_DEALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_CALLBACK_THREAD.with(|c| c.get()) {
            CB_REALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct CallbackAllocGuard;

impl CallbackAllocGuard {
    fn enter() -> Self {
        // Touch TLS before enabling so any first-access initialization happens outside the guard.
        COUNT_CALLBACK_THREAD.with(|c| c.set(false));
        CB_ALLOCS.store(0, Ordering::SeqCst);
        CB_DEALLOCS.store(0, Ordering::SeqCst);
        CB_REALLOCS.store(0, Ordering::SeqCst);
        COUNT_CALLBACK_THREAD.with(|c| c.set(true));
        Self
    }
}

impl Drop for CallbackAllocGuard {
    fn drop(&mut self) {
        COUNT_CALLBACK_THREAD.with(|c| c.set(false));
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn stereo_sine_clip(sample_rate: u32, freq_hz: f32, frames: usize, amp: f32) -> Arc<AudioClip> {
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let phase = TAU * freq_hz * (i as f32) / (sample_rate as f32);
        let l = phase.sin() * amp;
        let r = (phase + 0.35).sin() * amp;
        samples.push(l);
        samples.push(r);
    }
    Arc::new(AudioClip {
        sample_rate,
        channels: 2,
        samples,
    })
}

fn unique_temp_wav(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "zulvox-a3-{tag}-{}-{nanos}.wav",
        std::process::id()
    ))
}

fn estimate_frequency_hz(mono_or_interleaved_left: &[f32], step: usize, sample_rate: u32) -> f32 {
    let mut crossings = Vec::new();
    let mut idx = 0usize;
    while idx + step < mono_or_interleaved_left.len() {
        let a = mono_or_interleaved_left[idx];
        let b = mono_or_interleaved_left[idx + step];
        if a <= 0.0 && b > 0.0 {
            let frac = if (b - a).abs() > 1e-9 {
                -a / (b - a)
            } else {
                0.0
            };
            crossings.push((idx / step) as f32 + frac);
        }
        idx += step;
    }
    if crossings.len() < 2 {
        return 0.0;
    }
    let span = crossings.last().unwrap() - crossings.first().unwrap();
    let cycles = (crossings.len() - 1) as f32;
    (cycles / span) * sample_rate as f32
}

#[derive(Debug)]
struct InstrumentedReader {
    inner: Cursor<Vec<u8>>,
    io_ops: Arc<AtomicU64>,
    forbidden_thread: ThreadId,
    touched_forbidden_thread: Arc<AtomicBool>,
}

impl Read for InstrumentedReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.io_ops.fetch_add(1, Ordering::Relaxed);
        if thread::current().id() == self.forbidden_thread {
            self.touched_forbidden_thread.store(true, Ordering::SeqCst);
        }
        self.inner.read(buf)
    }
}

impl Seek for InstrumentedReader {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.io_ops.fetch_add(1, Ordering::Relaxed);
        if thread::current().id() == self.forbidden_thread {
            self.touched_forbidden_thread.store(true, Ordering::SeqCst);
        }
        self.inner.seek(pos)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn duration_pitch_and_waveform_parity_across_sample_rates_and_block_sizes() {
    let rates = [22_050u32, 44_100, 48_000];
    let block_sizes = [64usize, 256, 512, 1024];

    for &src_sr in &rates {
        let duration_s = 0.25_f32;
        let src_frames = (src_sr as f32 * duration_s).round() as usize;
        let clip_orig = stereo_sine_clip(src_sr, 440.0, src_frames, 0.6);
        let wav_bytes = encode_wav_pcm16(&clip_orig);
        let clip_pcm16 = Arc::new(decode_wav(&wav_bytes).expect("decode pcm16"));

        let wav_path = unique_temp_wav(&format!("parity-{src_sr}"));
        std::fs::write(&wav_path, &wav_bytes).expect("write wav");

        for &out_sr in &rates {
            let expected_out_frames =
                ((src_frames as f64) * f64::from(out_sr) / f64::from(src_sr)).round() as usize;

            for &blk_frames in &block_sizes {
                let mut dec_eng = AudioEngine::new("dec", out_sr);
                dec_eng.play_with_options(
                    PlayRequest {
                        clip: Arc::clone(&clip_pcm16),
                        label: "dec".to_string(),
                        position: None,
                        volume: 1.0,
                        spatial: false,
                        looped: false,
                        max_distance: 20.0,
                    },
                    AudioPlayOptions {
                        bus: AudioBus::Music,
                        ..AudioPlayOptions::default()
                    },
                );

                let stream_src = AudioStreamSource::open_wav(&wav_path, false).expect("open wav");
                let mut stm_eng = AudioEngine::new("stm", out_sr);
                stm_eng.play_stream_with_options(
                    stream_src,
                    "stm",
                    1.0,
                    AudioBus::Music,
                    AudioPlayOptions {
                        bus: AudioBus::Music,
                        ..AudioPlayOptions::default()
                    },
                );
                assert!(stm_eng.wait_for_streams_warmup(src_frames, Duration::from_secs(2)));

                // Render enough blocks to cover the whole clip plus tail margin.
                let total_render_frames = expected_out_frames + blk_frames * 2;
                let mut dec_out = Vec::with_capacity(total_render_frames * 2);
                let mut stm_out = Vec::with_capacity(total_render_frames * 2);

                let mut rendered = 0usize;
                let mut blk = vec![0.0_f32; blk_frames * 2];
                while rendered < total_render_frames {
                    dec_eng.render_stereo_block(&mut blk);
                    dec_out.extend_from_slice(&blk);
                    stm_eng.render_stereo_block(&mut blk);
                    stm_out.extend_from_slice(&blk);
                    rendered += blk_frames;
                }

                // Both voices must have completed cleanly within the expected window.
                assert_eq!(dec_eng.active_voice_count(), 0);
                assert_eq!(stm_eng.active_voice_count(), 0);
                assert_eq!(stm_eng.stream_underruns(), 0);

                // Duration parity: last non-silent frame matches expected output frame count.
                let last_active_frame = |buf: &[f32]| -> usize {
                    let frames = buf.len() / 2;
                    (0..frames)
                        .rev()
                        .find(|&f| buf[f * 2].abs() > 1e-4 || buf[f * 2 + 1].abs() > 1e-4)
                        .map(|f| f + 1)
                        .unwrap_or(0)
                };
                let dec_dur = last_active_frame(&dec_out);
                let stm_dur = last_active_frame(&stm_out);
                assert!(
                    dec_dur.abs_diff(expected_out_frames) <= 8,
                    "decoded duration mismatch src={src_sr} out={out_sr} blk={blk_frames}: got {dec_dur}, expected ~{expected_out_frames}"
                );
                assert!(
                    stm_dur.abs_diff(dec_dur) <= 2,
                    "stream duration mismatch src={src_sr} out={out_sr} blk={blk_frames}: stm={stm_dur}, dec={dec_dur}"
                );

                // Pitch parity (~440 Hz).
                let analyze_len = (expected_out_frames.saturating_sub(32)) * 2;
                let dec_freq = estimate_frequency_hz(&dec_out[..analyze_len], 2, out_sr);
                let stm_freq = estimate_frequency_hz(&stm_out[..analyze_len], 2, out_sr);
                assert!(
                    (dec_freq - 440.0).abs() < 3.0,
                    "decoded pitch off at src={src_sr} out={out_sr}: {dec_freq} Hz"
                );
                assert!(
                    (stm_freq - 440.0).abs() < 3.0,
                    "stream pitch off at src={src_sr} out={out_sr}: {stm_freq} Hz"
                );

                // Sample-for-sample waveform parity.
                let max_diff = dec_out
                    .iter()
                    .zip(&stm_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "waveform parity failed at src={src_sr} out={out_sr} blk={blk_frames}: max_diff={max_diff}"
                );
            }
        }
        let _ = std::fs::remove_file(&wav_path);
    }
}

#[test]
fn loop_bounds_parity_across_rates_and_block_sizes() {
    for &src_sr in &[22_050u32, 44_100u32] {
        // Unique ramp with distinct values around loop boundaries so any loop/wrap offset is caught immediately.
        let total_src = 4_000usize;
        let clip_orig = stereo_sine_clip(src_sr, 330.0, total_src, 0.7);
        let wav_bytes = encode_wav_pcm16(&clip_orig);
        let clip_pcm16 = Arc::new(decode_wav(&wav_bytes).expect("decode"));
        let wav_path = unique_temp_wav(&format!("loop-{src_sr}"));
        std::fs::write(&wav_path, &wav_bytes).expect("write wav");

        let opts_cases = [
            AudioPlayOptions {
                bus: AudioBus::Music,
                loop_start_sample: Some(300),
                loop_end_sample: Some(1_500),
                ..AudioPlayOptions::default()
            },
            AudioPlayOptions {
                bus: AudioBus::Music,
                loop_start_s: Some(0.015),
                loop_end_s: Some(0.055),
                ..AudioPlayOptions::default()
            },
        ];

        for (case_idx, &opts) in opts_cases.iter().enumerate() {
            for &blk_frames in &[64usize, 256, 512, 1024] {
                let mut dec_eng = AudioEngine::new("dec", 48_000);
                dec_eng.play_with_options(
                    PlayRequest {
                        clip: Arc::clone(&clip_pcm16),
                        label: "dec-loop".to_string(),
                        position: None,
                        volume: 1.0,
                        spatial: false,
                        looped: true,
                        max_distance: 20.0,
                    },
                    opts,
                );

                let mut stream_src = AudioStreamSource::open_wav(&wav_path, true).expect("open");
                stream_src.set_ring_capacity_frames(32_768);
                let mut stm_eng = AudioEngine::new("stm", 48_000);
                stm_eng.play_stream_with_options(
                    stream_src,
                    "stm-loop",
                    1.0,
                    AudioBus::Music,
                    opts,
                );
                assert!(stm_eng.wait_for_streams_warmup(24_000, Duration::from_secs(2)));

                let mut blk_dec = vec![0.0_f32; blk_frames * 2];
                let mut blk_stm = vec![0.0_f32; blk_frames * 2];
                // Render ~0.5s (multiple full loop wraps across block boundaries).
                let blocks = (24_000 / blk_frames).max(8);
                for b in 0..blocks {
                    dec_eng.render_stereo_block(&mut blk_dec);
                    stm_eng.render_stereo_block(&mut blk_stm);
                    let max_diff = blk_dec
                        .iter()
                        .zip(&blk_stm)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_diff < 1e-4,
                        "loop parity mismatch case={case_idx} src_sr={src_sr} blk={blk_frames} iter={b}: max_diff={max_diff}"
                    );
                }
                assert_eq!(stm_eng.stream_underruns(), 0);
            }
        }
        let _ = std::fs::remove_file(&wav_path);
    }
}

#[test]
fn callback_performs_zero_heap_allocations_or_deallocations() {
    let clip = stereo_sine_clip(22_050, 440.0, 22_050, 0.4);
    let wav_bytes = encode_wav_pcm16(&clip);
    let wav_path = unique_temp_wav("zero-alloc");
    std::fs::write(&wav_path, &wav_bytes).expect("write wav");

    // 1. Direct AudioEngine::render_stereo_block with decoded + streamed voices + DSP + sidechain + adaptive music.
    let mut eng = AudioEngine::new("test", 48_000);
    eng.set_bus_dsp(
        AudioBus::Music,
        BusDspConfig {
            low_pass_hz: Some(4_000.0),
            high_pass_hz: Some(80.0),
            reverb_preset: ReverbPreset::Room,
            reverb_wet: 0.25,
        },
    );
    eng.set_sidechain_duck(SidechainDuckConfig::default());
    let vid_clip = eng.play_with_options(
        PlayRequest {
            clip: Arc::clone(&clip),
            label: "clip".to_string(),
            position: Some([1.0, 0.0, 2.0]),
            volume: 0.7,
            spatial: true,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Sfx,
            ..AudioPlayOptions::default()
        },
    );
    let src = AudioStreamSource::open_wav(&wav_path, true).expect("open");
    let vid_stm = eng.play_stream(src, "bgm", 0.8, AudioBus::Music);
    eng.set_adaptive_music(Some(AdaptiveMusicController::new(
        120.0,
        4,
        2.0,
        1.0,
        "explore".to_string(),
        vec![
            AdaptiveStemState {
                name: "explore".to_string(),
                voice_id: vid_stm,
                states: BTreeMap::from([("explore".to_string(), 1.0), ("combat".to_string(), 0.5)]),
                ..AdaptiveStemState::default()
            },
            AdaptiveStemState {
                name: "combat".to_string(),
                voice_id: vid_clip,
                states: BTreeMap::from([("explore".to_string(), 0.0), ("combat".to_string(), 1.0)]),
                ..AdaptiveStemState::default()
            },
        ],
    )));
    assert!(eng.wait_for_streams_warmup(4_096, Duration::from_secs(2)));

    let mut out_256 = vec![0.0_f32; 256 * 2];
    let mut out_1024 = vec![0.0_f32; 1024 * 2];
    {
        let _guard = CallbackAllocGuard::enter();
        for _ in 0..8 {
            eng.render_stereo_block(&mut out_256);
            eng.render_stereo_block(&mut out_1024);
        }
    }
    assert_eq!(
        CB_ALLOCS.load(Ordering::SeqCst),
        0,
        "render_stereo_block allocated"
    );
    assert_eq!(
        CB_DEALLOCS.load(Ordering::SeqCst),
        0,
        "render_stereo_block deallocated"
    );
    assert_eq!(
        CB_REALLOCS.load(Ordering::SeqCst),
        0,
        "render_stereo_block reallocated"
    );

    // 2. LockFreeAudioCallback::fill_output draining live commands + retiring stopped voices off-thread.
    let (controller, mut callback) = LockFreeAudioController::new_pair("cpal-sim", 48_000);
    let tmp_id = controller.play(PlayRequest {
        clip: Arc::clone(&clip),
        label: "sfx-transient".to_string(),
        position: None,
        volume: 0.5,
        spatial: false,
        looped: true,
        max_distance: 20.0,
    });
    let src2 = AudioStreamSource::open_wav(&wav_path, true).expect("open 2");
    let bgm_id = controller.play_stream_with_options(
        src2,
        "bgm-persist",
        0.8,
        AudioBus::Music,
        AudioPlayOptions {
            bus: AudioBus::Music,
            persistent: true,
            ..AudioPlayOptions::default()
        },
    );
    let combat_stem_id = controller.play_with_options(
        PlayRequest {
            clip: Arc::clone(&clip),
            label: "combat-stem".to_string(),
            position: None,
            volume: 0.7,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            persistent: true,
            ..AudioPlayOptions::default()
        },
    );
    assert!(callback.wait_for_streams_warmup(4_096, Duration::from_secs(2)));

    controller.set_adaptive_music(Some(
        AdaptiveMusicController::new(
            240.0,
            4,
            1.0,
            1.0,
            "explore".to_string(),
            vec![
                AdaptiveStemState {
                    name: "explore".to_string(),
                    voice_id: bgm_id,
                    states: BTreeMap::from([
                        ("explore".to_string(), 1.0),
                        ("combat".to_string(), 0.25),
                    ]),
                    sync_mode: AdaptiveStemSyncMode::Continuous,
                    ..AdaptiveStemState::default()
                },
                AdaptiveStemState {
                    name: "combat".to_string(),
                    voice_id: combat_stem_id,
                    states: BTreeMap::from([
                        ("explore".to_string(), 0.0),
                        ("combat".to_string(), 1.0),
                    ]),
                    sync_mode: AdaptiveStemSyncMode::RestartOnActive,
                    ..AdaptiveStemState::default()
                },
            ],
        )
        .with_persistent(true),
    ));

    // Enqueue control commands including Stop, StopNonPersistent, and Adaptive state transition
    // (which crosses a beat boundary and triggers RestartOnActive) while callback runs.
    controller.set_listener(Listener {
        position: [1.0, 0.0, 0.0],
        right: [1.0, 0.0, 0.0],
    });
    controller.set_bus_volume(AudioBus::Music, 0.6);
    controller.set_bus_muted(AudioBus::Ui, true);
    controller.set_bus_dsp(
        AudioBus::Music,
        BusDspConfig {
            low_pass_hz: Some(3_000.0),
            high_pass_hz: None,
            reverb_preset: ReverbPreset::Hall,
            reverb_wet: 0.2,
        },
    );
    controller.stop(tmp_id);
    controller.stop_non_persistent();
    controller.set_adaptive_music_state("combat");

    let mut cb_buf = vec![0.0_f32; 512 * 2];
    {
        let _guard = CallbackAllocGuard::enter();
        for _ in 0..30 {
            callback.fill_output(&mut cb_buf, 2);
        }
    }
    assert_eq!(CB_ALLOCS.load(Ordering::SeqCst), 0, "fill_output allocated");
    assert_eq!(
        CB_DEALLOCS.load(Ordering::SeqCst),
        0,
        "fill_output deallocated"
    );
    assert_eq!(
        CB_REALLOCS.load(Ordering::SeqCst),
        0,
        "fill_output reallocated"
    );

    controller.reclaim_retired();
    assert_eq!(controller.status().callback_underruns, 0);
    assert_eq!(
        controller.status().adaptive_music_state.as_deref(),
        Some("combat")
    );
    let _ = std::fs::remove_file(&wav_path);
}

#[test]
fn callback_performs_zero_disk_io_after_warmup() {
    // 0.1s clip @ 44,100 Hz = 4,410 frames (< 8,192 ring capacity) so after warmup the entire
    // stream sits inside the lock-free ring and zero disk reads occur during callback rendering.
    let clip = stereo_sine_clip(44_100, 440.0, 4_410, 0.5);
    let wav_bytes = encode_wav_pcm16(&clip);

    let io_ops = Arc::new(AtomicU64::new(0));
    let touched_forbidden = Arc::new(AtomicBool::new(false));
    let (cb_tid_tx, cb_tid_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel();

    let (controller, mut callback) = LockFreeAudioController::new_pair("io-test", 48_000);
    let touched_cb = Arc::clone(&touched_forbidden);
    let cb_thread = thread::spawn(move || {
        cb_tid_tx.send(thread::current().id()).unwrap();
        go_rx.recv().unwrap();
        let mut cb_buf = vec![0.0_f32; 256 * 2];
        for _ in 0..30 {
            callback.fill_output(&mut cb_buf, 2);
        }
        assert!(!touched_cb.load(Ordering::SeqCst));
        callback
    });

    let cb_tid = cb_tid_rx.recv().unwrap();
    let reader = InstrumentedReader {
        inner: Cursor::new(wav_bytes),
        io_ops: Arc::clone(&io_ops),
        forbidden_thread: cb_tid,
        touched_forbidden_thread: Arc::clone(&touched_forbidden),
    };
    let mut source = AudioStreamSource::open_pcm16_reader(reader, "mem.wav", false).expect("open");
    source.set_ring_capacity_frames(8_192);

    controller.play_stream(source, "short-stm", 1.0, AudioBus::Music);
    // Give the background worker a brief moment to finish buffering all 4,410 frames and hit EOF.
    thread::sleep(Duration::from_millis(25));

    let ops_after_warmup = io_ops.load(Ordering::SeqCst);
    go_tx.send(()).unwrap();
    let _callback = cb_thread.join().expect("join callback thread");

    assert_eq!(
        io_ops.load(Ordering::SeqCst),
        ops_after_warmup,
        "no stream I/O should happen after warmup on buffered clip"
    );
    assert!(
        !touched_forbidden.load(Ordering::SeqCst),
        "stream reader must never be accessed on callback thread"
    );
    assert_eq!(controller.status().stream_underruns, 0);
}

#[test]
fn slow_read_triggers_stream_underruns_without_panics_or_callback_underruns() {
    let clip = stereo_sine_clip(48_000, 440.0, 4_096, 0.5);
    let wav_bytes = encode_wav_pcm16(&clip);
    let wav_path = unique_temp_wav("slow-read");
    std::fs::write(&wav_path, &wav_bytes).expect("write wav");

    let mut source = AudioStreamSource::open_wav(&wav_path, false).expect("open");
    source.set_ring_capacity_frames(64);
    source.set_read_delay(Some(Duration::from_millis(25)));

    let (controller, mut callback) = LockFreeAudioController::new_pair("slow-test", 48_000);
    controller.play_stream(source, "slow-bgm", 1.0, AudioBus::Music);

    // Immediately pull blocks faster than the 25 ms/chunk reader can supply frames.
    let mut buf = vec![0.0_f32; 256 * 2];
    for _ in 0..6 {
        callback.fill_output(&mut buf, 2);
        assert!(
            buf.iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );
    }
    assert!(
        controller.status().stream_underruns > 0,
        "expected stream_underruns > 0 on slow read"
    );
    assert_eq!(controller.status().callback_underruns, 0);

    // Let slow reads supply frames and verify playback recovers with non-zero audio.
    thread::sleep(Duration::from_millis(90));
    let mut recovered_energy = 0.0_f32;
    for _ in 0..6 {
        callback.fill_output(&mut buf, 2);
        recovered_energy += buf.iter().map(|s| s.abs()).sum::<f32>();
    }
    assert!(
        recovered_energy > 1.0,
        "expected playback recovery after slow read"
    );

    let _ = std::fs::remove_file(&wav_path);
}

#[test]
fn concurrent_bus_changes_and_scene_transitions_never_silence_callback() {
    let clip = stereo_sine_clip(22_050, 330.0, 22_050, 0.4);
    let wav_bytes = encode_wav_pcm16(&clip);
    let wav_path = unique_temp_wav("stress");
    std::fs::write(&wav_path, &wav_bytes).expect("write wav");

    let (controller, mut callback) = LockFreeAudioController::new_pair("stress", 48_000);
    let controller = Arc::new(controller);

    let persistent_src = AudioStreamSource::open_wav(&wav_path, true).expect("open");
    let persist_id = controller.play_stream_with_options(
        persistent_src,
        "persist-bgm",
        0.7,
        AudioBus::Music,
        AudioPlayOptions {
            bus: AudioBus::Music,
            persistent: true,
            ..AudioPlayOptions::default()
        },
    );
    assert!(callback.wait_for_streams_warmup(4_096, Duration::from_secs(2)));

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_cb = Arc::clone(&stop_flag);
    let bad_sample = Arc::new(AtomicBool::new(false));
    let bad_cb = Arc::clone(&bad_sample);

    let cb_thread = thread::spawn(move || {
        let mut buf = [0.0_f32; 256 * 2];
        while !stop_cb.load(Ordering::Acquire) {
            callback.fill_output(&mut buf, 2);
            if !buf
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
            {
                bad_cb.store(true, Ordering::SeqCst);
            }
            thread::sleep(Duration::from_millis(1));
        }
    });

    for step in 0..40u32 {
        let transient_src = AudioStreamSource::open_wav(&wav_path, true).expect("open");
        let _t_stm = controller.play_stream_with_options(
            transient_src,
            "scene-amb",
            0.3,
            AudioBus::Ambient,
            AudioPlayOptions {
                bus: AudioBus::Ambient,
                persistent: false,
                ..AudioPlayOptions::default()
            },
        );
        let _t_sfx = controller.play(PlayRequest {
            clip: Arc::clone(&clip),
            label: "sfx".to_string(),
            position: None,
            volume: 0.4,
            spatial: false,
            looped: false,
            max_distance: 20.0,
        });
        controller.set_bus_volume(AudioBus::Music, 0.4 + 0.5 * ((step % 5) as f32 / 5.0));
        controller.set_bus_muted(AudioBus::Sfx, step % 3 == 0);
        controller.set_bus_dsp(
            AudioBus::Music,
            BusDspConfig {
                low_pass_hz: Some(2_000.0 + (step as f32) * 50.0),
                high_pass_hz: None,
                reverb_preset: ReverbPreset::Room,
                reverb_wet: 0.15,
            },
        );
        if step % 4 == 0 {
            controller.stop_non_persistent();
        }
        thread::sleep(Duration::from_millis(2));
    }

    // Final scene transition leaves only the persistent music stream active.
    controller.stop_non_persistent();
    thread::sleep(Duration::from_millis(20));

    stop_flag.store(true, Ordering::Release);
    cb_thread.join().expect("join callback thread");
    controller.reclaim_retired();

    let st = controller.status();
    assert!(!bad_sample.load(Ordering::SeqCst));
    assert_eq!(st.callback_underruns, 0);
    assert_eq!(st.active_voices, 1);
    assert!(controller.stop(persist_id));

    let _ = std::fs::remove_file(&wav_path);
}

#[test]
fn spsc_ring_concurrent_fifo_stress() {
    const TOTAL: usize = 50_000;
    let (mut prod, mut cons) = spsc_channel::<RingStereoFrame>(64);

    let producer = thread::spawn(move || {
        let mut i = 0usize;
        while i < TOTAL {
            let item = RingStereoFrame {
                left: i as f32,
                right: -(i as f32),
                epoch: (i / 1000) as u64,
            };
            if prod.push(item).is_ok() {
                i += 1;
            } else {
                thread::yield_now();
            }
        }
    });

    let mut received = 0usize;
    while received < TOTAL {
        if let Some(rf) = cons.pop() {
            assert_eq!(rf.left, received as f32);
            assert_eq!(rf.right, -(received as f32));
            assert_eq!(rf.epoch, (received / 1000) as u64);
            received += 1;
        } else {
            thread::yield_now();
        }
    }

    producer.join().expect("join producer");
    assert_eq!(cons.available_read(), 0);
}
