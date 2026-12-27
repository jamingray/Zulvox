use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use zulvox_audio::{
    AdaptiveMusicController, AdaptiveStemState, AudioBackend, AudioBus, AudioClip, AudioEngine,
    AudioPlayOptions, AudioStreamSource, BusDspConfig, Listener, LockFreeAudioController,
    PlayRequest, ReverbPreset, SidechainDuckConfig, decode_wav, encode_wav_pcm16,
};

struct ChallengerAlloc;

thread_local! {
    static COUNT_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: ChallengerAlloc = ChallengerAlloc;

unsafe impl GlobalAlloc for ChallengerAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_THIS_THREAD.with(|c| c.get()) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNT_THIS_THREAD.with(|c| c.get()) {
            DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_THIS_THREAD.with(|c| c.get()) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct AllocGuard;

impl AllocGuard {
    fn enter() -> Self {
        COUNT_THIS_THREAD.with(|c| c.set(false));
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        DEALLOC_COUNT.store(0, Ordering::SeqCst);
        REALLOC_COUNT.store(0, Ordering::SeqCst);
        COUNT_THIS_THREAD.with(|c| c.set(true));
        Self
    }
}

impl Drop for AllocGuard {
    fn drop(&mut self) {
        COUNT_THIS_THREAD.with(|c| c.set(false));
    }
}

fn sine_clip(
    sample_rate: u32,
    channels: u16,
    freq_hz: f32,
    frames: usize,
    amp: f32,
) -> Arc<AudioClip> {
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    for i in 0..frames {
        let phase = TAU * freq_hz * (i as f32) / (sample_rate as f32);
        let l = phase.sin() * amp;
        samples.push(l);
        if channels >= 2 {
            let r = (phase + 0.25).sin() * amp;
            samples.push(r);
        }
    }
    Arc::new(AudioClip {
        sample_rate,
        channels,
        samples,
    })
}

fn temp_wav_path(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "zulvox-challenger-a3-{tag}-{}-{nanos}.wav",
        std::process::id()
    ))
}

fn estimate_freq_hz(interleaved_stereo: &[f32], sample_rate: u32) -> f32 {
    let mut crossings = Vec::new();
    let mut idx = 0usize;
    while idx + 2 < interleaved_stereo.len() {
        let a = interleaved_stereo[idx];
        let b = interleaved_stereo[idx + 2];
        if a <= 0.0 && b > 0.0 {
            let frac = if (b - a).abs() > 1e-9 {
                -a / (b - a)
            } else {
                0.0
            };
            crossings.push((idx / 2) as f32 + frac);
        }
        idx += 2;
    }
    if crossings.len() < 2 {
        return 0.0;
    }
    let span = crossings.last().unwrap() - crossings.first().unwrap();
    let cycles = (crossings.len() - 1) as f32;
    (cycles / span) * sample_rate as f32
}

#[test]
fn a3_challenger_22050_and_11025_odd_block_sizes_exact_duration_and_pitch() {
    let out_sr = 48_000u32;
    let odd_blocks = [73usize, 137usize];

    for &(src_sr, channels, freq_hz) in &[
        (22_050u32, 2u16, 440.0f32),
        (11_025u32, 2u16, 330.0f32),
        (11_025u32, 1u16, 440.0f32),
    ] {
        let duration_s = 0.28_f32;
        let src_frames = (src_sr as f32 * duration_s).round() as usize;
        let clip_raw = sine_clip(src_sr, channels, freq_hz, src_frames, 0.65);
        let wav_bytes = encode_wav_pcm16(&clip_raw);
        let clip_pcm16 = Arc::new(decode_wav(&wav_bytes).expect("decode wav"));

        let wav_path = temp_wav_path(&format!("{src_sr}-ch{channels}"));
        std::fs::write(&wav_path, &wav_bytes).expect("write wav");

        let expected_out_frames =
            ((src_frames as f64) * f64::from(out_sr) / f64::from(src_sr)).round() as usize;

        for &blk_frames in &odd_blocks {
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

            let total_render_frames = expected_out_frames + blk_frames * 3;
            let mut dec_out = Vec::with_capacity(total_render_frames * 2);
            let mut stm_out = Vec::with_capacity(total_render_frames * 2);
            let mut blk = vec![0.0_f32; blk_frames * 2];

            let mut rendered = 0usize;
            while rendered < total_render_frames {
                dec_eng.render_stereo_block(&mut blk);
                dec_out.extend_from_slice(&blk);
                stm_eng.render_stereo_block(&mut blk);
                stm_out.extend_from_slice(&blk);
                rendered += blk_frames;
            }

            assert_eq!(dec_eng.active_voice_count(), 0);
            assert_eq!(stm_eng.active_voice_count(), 0);
            assert_eq!(stm_eng.stream_underruns(), 0);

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
                dec_dur.abs_diff(expected_out_frames) <= 10,
                "decoded duration off src={src_sr} ch={channels} blk={blk_frames}: got {dec_dur}, expected {expected_out_frames}"
            );
            assert!(
                stm_dur.abs_diff(dec_dur) <= 2,
                "stream vs decoded duration mismatch src={src_sr} ch={channels} blk={blk_frames}: stm={stm_dur} dec={dec_dur}"
            );

            let analyze_len = (expected_out_frames.saturating_sub(64)) * 2;
            let stm_freq = estimate_freq_hz(&stm_out[..analyze_len], out_sr);
            assert!(
                (stm_freq - freq_hz).abs() < 3.5,
                "stream pitch mismatch src={src_sr} ch={channels} blk={blk_frames}: got {stm_freq} Hz vs {freq_hz} Hz"
            );

            let max_diff = dec_out
                .iter()
                .zip(&stm_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "stream vs decoded sample mismatch src={src_sr} ch={channels} blk={blk_frames}: max_diff={max_diff}"
            );
        }

        let _ = std::fs::remove_file(&wav_path);
    }
}

#[test]
fn a3_challenger_slow_reader_contention_odd_blocks_zero_callback_allocs() {
    let clip_22k = sine_clip(22_050, 2, 440.0, 22_050, 0.5);
    let wav_bytes = encode_wav_pcm16(&clip_22k);
    let wav_path = temp_wav_path("slow-odd-alloc");
    std::fs::write(&wav_path, &wav_bytes).expect("write wav");

    let mut source = AudioStreamSource::open_wav(&wav_path, true).expect("open wav");
    source.set_ring_capacity_frames(48);
    source.set_read_delay(Some(Duration::from_millis(8)));

    let (controller, mut callback) = LockFreeAudioController::new_pair("challenger-slow", 48_000);
    let controller = Arc::new(controller);
    controller.set_bus_dsp(
        AudioBus::Music,
        BusDspConfig {
            low_pass_hz: Some(5_000.0),
            high_pass_hz: Some(60.0),
            reverb_preset: ReverbPreset::Room,
            reverb_wet: 0.2,
        },
    );
    controller.set_sidechain_duck(SidechainDuckConfig::default());
    let _stm_id = controller.play_stream(source, "slow-22k", 0.9, AudioBus::Music);

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_ctrl = Arc::clone(&stop_flag);
    let ctrl_ref = Arc::clone(&controller);

    // Concurrent control-thread mutator spamming commands while callback renders odd blocks.
    let ctrl_thread = thread::spawn(move || {
        let mut i = 0u32;
        while !stop_ctrl.load(Ordering::Acquire) {
            ctrl_ref.set_bus_volume(AudioBus::Music, 0.5 + 0.4 * ((i % 4) as f32 / 4.0));
            ctrl_ref.set_listener(Listener {
                position: [(i % 5) as f32, 0.0, 0.0],
                right: [1.0, 0.0, 0.0],
            });
            ctrl_ref.set_bus_dsp(
                AudioBus::Music,
                BusDspConfig {
                    low_pass_hz: Some(3_000.0 + (i % 10) as f32 * 100.0),
                    high_pass_hz: Some(80.0),
                    reverb_preset: ReverbPreset::Room,
                    reverb_wet: 0.15,
                },
            );
            ctrl_ref.reclaim_retired();
            i = i.wrapping_add(1);
            thread::sleep(Duration::from_millis(1));
        }
    });

    let mut blk_73 = [0.0_f32; 73 * 2];
    let mut blk_137 = [0.0_f32; 137 * 2];

    // Warmup one pass before measuring allocs so thread-local/stack is settled.
    callback.fill_output(&mut blk_73, 2);

    {
        let _guard = AllocGuard::enter();
        for i in 0..24 {
            if i % 2 == 0 {
                callback.fill_output(&mut blk_73, 2);
            } else {
                callback.fill_output(&mut blk_137, 2);
            }
            assert!(
                blk_73
                    .iter()
                    .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
            );
            assert!(
                blk_137
                    .iter()
                    .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
            );
        }
    }

    stop_flag.store(true, Ordering::Release);
    ctrl_thread.join().expect("join ctrl");

    assert_eq!(
        ALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "callback allocated under contention"
    );
    assert_eq!(
        DEALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "callback deallocated under contention"
    );
    assert_eq!(
        REALLOC_COUNT.load(Ordering::SeqCst),
        0,
        "callback reallocated under contention"
    );

    let st = controller.status();
    assert_eq!(st.callback_underruns, 0);
    assert!(
        st.stream_underruns > 0,
        "expected stream underruns with 48-frame ring & 8ms read delay"
    );

    let _ = std::fs::remove_file(&wav_path);
}

#[test]
fn a3_challenger_adaptive_state_transition_callback_alloc_check() {
    // Probe whether AdaptiveMusicController state transition inside LockFreeAudioCallback allocates!
    let clip = sine_clip(11_025, 2, 440.0, 11_025, 0.4);
    let (controller, mut callback) = LockFreeAudioController::new_pair("adaptive-alloc", 48_000);
    let v1 = controller.play(PlayRequest {
        clip: Arc::clone(&clip),
        label: "stem1".to_string(),
        position: None,
        volume: 0.8,
        spatial: false,
        looped: true,
        max_distance: 20.0,
    });
    let mut states = std::collections::BTreeMap::new();
    states.insert("explore".to_string(), 1.0);
    states.insert("combat".to_string(), 0.2);
    controller.set_adaptive_music(Some(AdaptiveMusicController::new(
        120.0,
        4,
        1.0,
        1.0,
        "explore".to_string(),
        vec![AdaptiveStemState {
            name: "stem1".to_string(),
            voice_id: v1,
            states,
            ..AdaptiveStemState::default()
        }],
    )));

    let mut blk = [0.0_f32; 137 * 2];
    callback.fill_output(&mut blk, 2);

    controller.set_adaptive_music_state("combat");
    {
        let _guard = AllocGuard::enter();
        for _ in 0..10 {
            callback.fill_output(&mut blk, 2);
        }
    }

    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let deallocs = DEALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, deallocs, reallocs),
        (0, 0, 0),
        "adaptive music state transition inside callback should not allocate/deallocate/reallocate, got alloc={allocs} dealloc={deallocs} realloc={reallocs}"
    );
}
