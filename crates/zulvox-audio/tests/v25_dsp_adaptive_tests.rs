use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::sync::Arc;

use zulvox_audio::{
    AdaptiveMusicController, AdaptiveStemState, AdaptiveStemSyncMode, AudioAttenuation,
    AudioBackend, AudioBus, AudioClip, AudioEngine, AudioPlayOptions, AudioStreamSource,
    BusDspConfig, NullAudioBackend, PlayRequest, ReverbPreset, SAMPLE_RATE, SidechainDuckConfig,
    encode_wav_pcm16,
};

fn sine_clip(freq_hz: f32, frames: usize, amp: f32) -> Arc<AudioClip> {
    let samples: Vec<f32> = (0..frames)
        .map(|i| (2.0 * PI * freq_hz * i as f32 / SAMPLE_RATE as f32).sin() * amp)
        .collect();
    Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples,
    })
}

fn rms(buf: &[f32]) -> f32 {
    if buf.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = buf.iter().map(|s| s * s).sum();
    (sum_sq / buf.len() as f32).sqrt()
}

#[test]
fn biquad_low_pass_attenuates_high_frequencies() {
    let high = sine_clip(8_000.0, 4_800, 0.7);
    let mut dry = AudioEngine::new("test", SAMPLE_RATE);
    dry.play_with_options(
        PlayRequest {
            clip: Arc::clone(&high),
            label: "hi".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Sfx,
            attenuation: AudioAttenuation::Linear,
            ref_distance: 1.0,
            rolloff: 1.0,
            ..AudioPlayOptions::default()
        },
    );
    let mut dry_buf = vec![0.0_f32; 4_800 * 2];
    dry.render_stereo_block(&mut dry_buf);

    let mut wet = AudioEngine::new("test", SAMPLE_RATE);
    wet.set_bus_dsp(
        AudioBus::Sfx,
        BusDspConfig {
            low_pass_hz: Some(600.0),
            high_pass_hz: None,
            reverb_preset: ReverbPreset::Off,
            reverb_wet: 0.0,
        },
    );
    wet.play_with_options(
        PlayRequest {
            clip: high,
            label: "hi".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Sfx,
            ..AudioPlayOptions::default()
        },
    );
    let mut wet_buf = vec![0.0_f32; 4_800 * 2];
    wet.render_stereo_block(&mut wet_buf);

    assert!(
        rms(&wet_buf[2_000..]) < rms(&dry_buf[2_000..]) * 0.15,
        "expected strong low-pass attenuation: dry={} wet={}",
        rms(&dry_buf[2_000..]),
        rms(&wet_buf[2_000..])
    );
}

#[test]
fn stereo_reverb_produces_decay_tail_after_impulse() {
    let mut samples = vec![0.0_f32; 4_800];
    samples[0] = 0.9;
    let imp = Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples,
    });
    let mut eng = AudioEngine::new("test", SAMPLE_RATE);
    eng.set_bus_dsp(
        AudioBus::Ambient,
        BusDspConfig {
            low_pass_hz: None,
            high_pass_hz: None,
            reverb_preset: ReverbPreset::Cathedral,
            reverb_wet: 0.75,
        },
    );
    eng.play_with_options(
        PlayRequest {
            clip: imp,
            label: "imp".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: false,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Ambient,
            ..AudioPlayOptions::default()
        },
    );
    let mut buf = vec![0.0_f32; 4_800 * 2];
    eng.render_stereo_block(&mut buf);
    assert!(
        rms(&buf[4_000..]) > 0.002,
        "expected non-zero cathedral reverb tail, got {}",
        rms(&buf[4_000..])
    );
}

#[test]
fn sidechain_ducking_attenuates_music_and_recovers() {
    let music = sine_clip(220.0, 2_400, 0.5);
    let sfx = sine_clip(440.0, 4_800, 0.8);
    let mut eng = AudioEngine::new("test", SAMPLE_RATE);
    eng.set_sidechain_duck(SidechainDuckConfig {
        source_bus: AudioBus::Sfx,
        target_bus: AudioBus::Music,
        duck_gain: 0.2,
        attack_ms: 5.0,
        release_ms: 20.0,
        threshold: 0.1,
    });
    eng.play_with_options(
        PlayRequest {
            clip: music,
            label: "mus".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            ..AudioPlayOptions::default()
        },
    );
    // Measure unducked baseline.
    let mut base = vec![0.0_f32; 512 * 2];
    eng.render_stereo_block(&mut base);
    let base_rms = rms(&base);

    // Trigger loud SFX burst and mute SFX bus output? Instead inspect sidechain via quiet source
    // by stopping SFX after ducking and comparing music RMS during/after ducking with direct test:
    let mut sfx_id = eng.play_with_options(
        PlayRequest {
            clip: sfx,
            label: "boom".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: false,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Sfx,
            ..AudioPlayOptions::default()
        },
    );
    let mut duck_block = vec![0.0_f32; 512 * 2];
    for _ in 0..8 {
        eng.render_stereo_block(&mut duck_block);
    }
    // Remove SFX so only ducked Music remains immediately on next block.
    eng.stop(sfx_id);
    sfx_id = 0;
    let _ = sfx_id;
    let mut right_after = vec![0.0_f32; 256 * 2];
    eng.render_stereo_block(&mut right_after);
    assert!(
        rms(&right_after) < base_rms * 0.75,
        "expected ducked music RMS right after SFX stop: base={base_rms} after={}",
        rms(&right_after)
    );
    for _ in 0..30 {
        eng.render_stereo_block(&mut right_after);
    }
    assert!(
        rms(&right_after) > base_rms * 0.8,
        "expected music RMS to recover: base={base_rms} recovered={}",
        rms(&right_after)
    );
}

#[test]
fn adaptive_music_beat_quantized_crossfade_and_wav_streaming_work() {
    let tmp = std::env::temp_dir().join(format!("zulvox_stream_{}.wav", std::process::id()));
    let clip = sine_clip(330.0, 24_000, 0.5);
    let wav_bytes = encode_wav_pcm16(&clip);
    std::fs::write(&tmp, &wav_bytes).expect("write wav");

    let mut eng = AudioEngine::new("test", SAMPLE_RATE);
    let src_a = AudioStreamSource::open_wav(&tmp, true).expect("open stream a");
    let src_b = AudioStreamSource::open_wav(&tmp, true).expect("open stream b");
    let vid_a = eng.play_stream(src_a, "explore", 1.0, AudioBus::Music);
    let vid_b = eng.play_stream(src_b, "sanctum", 1.0, AudioBus::Music);

    let ctrl = AdaptiveMusicController::new(
        120.0,
        4,
        1.0,
        1.0,
        "explore".to_string(),
        vec![
            AdaptiveStemState {
                name: "explore".to_string(),
                voice_id: vid_a,
                states: BTreeMap::from([
                    ("explore".to_string(), 1.0),
                    ("sanctum".to_string(), 0.0),
                ]),
                current_gain: 1.0,
                start_gain: 1.0,
                target_gain: 1.0,
                ..AdaptiveStemState::default()
            },
            AdaptiveStemState {
                name: "sanctum".to_string(),
                voice_id: vid_b,
                states: BTreeMap::from([
                    ("explore".to_string(), 0.0),
                    ("sanctum".to_string(), 1.0),
                ]),
                current_gain: 0.0,
                start_gain: 0.0,
                target_gain: 0.0,
                ..AdaptiveStemState::default()
            },
        ],
    );
    eng.set_adaptive_music(Some(ctrl));
    assert_eq!(
        eng.status().adaptive_music_state.as_deref(),
        Some("explore")
    );

    eng.set_adaptive_music_state("sanctum");
    // Render 2 seconds (4 beats at 120 BPM) so quantized transition starts and completes.
    let mut blk = vec![0.0_f32; 4_800 * 2];
    for _ in 0..20 {
        eng.render_stereo_block(&mut blk);
    }
    assert_eq!(
        eng.status().adaptive_music_state.as_deref(),
        Some("sanctum")
    );
    assert!(rms(&blk) > 0.1, "expected streamed music output");

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn sample_accurate_loop_across_block_boundaries_and_interpolation_wrap() {
    // 100 frames where frame `i` has unique value `i as f32 / 1000.0`.
    let samples: Vec<f32> = (0..100).map(|i| i as f32 / 1000.0).collect();
    let clip = Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples: samples.clone(),
    });

    let mut eng = AudioEngine::new("test", SAMPLE_RATE);
    eng.play_with_options(
        PlayRequest {
            clip,
            label: "loop-test".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            loop_start_sample: Some(20),
            loop_end_sample: Some(60),
            ..AudioPlayOptions::default()
        },
    );

    // Render using odd block sizes that cross the loop boundary (frame 60 -> frame 20).
    let mut rendered_left = Vec::new();
    for block_frames in [37usize, 29, 41, 33] {
        let mut blk = vec![0.0_f32; block_frames * 2];
        eng.render_stereo_block(&mut blk);
        for f in 0..block_frames {
            rendered_left.push(blk[f * 2]);
        }
    }

    // Expected frame sequence: 0..60 (60 frames), then 20..60 (40 frames), then 20..60 (40 frames).
    let mut expected_indices: Vec<usize> = (0..60).collect();
    expected_indices.extend(20..60);
    expected_indices.extend(20..60);
    assert_eq!(rendered_left.len(), 140);
    for (i, &actual) in rendered_left.iter().enumerate() {
        let exp = samples[expected_indices[i]];
        assert!(
            (actual - exp).abs() < 1e-6,
            "frame {i}: expected {exp} (idx {}), got {actual}",
            expected_indices[i]
        );
    }

    // Verify interpolation wraps idx1 from eff_end - 1 -> eff_start instead of reading frame eff_end (60).
    // At 24 kHz played into 48 kHz (step = 0.5), frame 59.5 must interpolate halfway between 59 and 20!
    let mut half_samples = vec![0.0_f32; 100];
    half_samples[59] = 0.4;
    half_samples[20] = 0.8;
    half_samples[60] = -0.9; // Sentinel outside loop_end_sample that MUST NOT bleed into interpolation.
    let half_clip = Arc::new(AudioClip {
        sample_rate: 24_000,
        channels: 1,
        samples: half_samples,
    });
    let mut eng2 = AudioEngine::new("test", 48_000);
    eng2.play_with_options(
        PlayRequest {
            clip: half_clip,
            label: "interp-wrap".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            loop_start_sample: Some(20),
            loop_end_sample: Some(60),
            ..AudioPlayOptions::default()
        },
    );
    // 60 clip frames at step 0.5 = 120 output frames; frame 59.5 is output frame 119.
    let mut out2 = vec![0.0_f32; 122 * 2];
    eng2.render_stereo_block(&mut out2);
    let interp_sample = out2[119 * 2];
    assert!(
        (interp_sample - 0.6).abs() < 1e-5,
        "expected wrapped interpolation 0.5*(0.4+0.8)=0.6, got {interp_sample}"
    );
    let wrapped_sample = out2[120 * 2];
    assert!(
        (wrapped_sample - 0.8).abs() < 1e-5,
        "expected exact wrap back to frame 20 (0.8), got {wrapped_sample}"
    );
}

#[test]
fn non_48khz_loop_seconds_conversion_and_stream_loop_points() {
    let sr = 22_050u32;
    let total_frames = 1_000usize;
    // Construct clip where samples[0..441] = 0.25 and samples[441..] = -0.9 (sentinel past 0.02s).
    let mut samples = vec![0.25_f32; total_frames];
    for s in samples.iter_mut().take(221) {
        *s = 0.5; // intro [0..221)
    }
    for s in samples.iter_mut().skip(441) {
        *s = -0.9; // past loop_end_s = 0.02s at 22,050 Hz (441 frames)
    }
    let clip = Arc::new(AudioClip {
        sample_rate: sr,
        channels: 1,
        samples,
    });

    // Render at 22,050 Hz so step == 1.0 and sample counts map 1:1.
    let mut eng = AudioEngine::new("test", sr);
    eng.play_with_options(
        PlayRequest {
            clip: Arc::clone(&clip),
            label: "22k-clip".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            loop_start_s: Some(0.01), // round(0.01 * 22050) = 221
            loop_end_s: Some(0.02),   // round(0.02 * 22050) = 441
            ..AudioPlayOptions::default()
        },
    );
    let mut blk = vec![0.0_f32; 700 * 2];
    eng.render_stereo_block(&mut blk);
    for f in 0..221 {
        assert!((blk[f * 2] - 0.5).abs() < 1e-6, "intro frame {f}");
    }
    for f in 221..700 {
        assert!(
            (blk[f * 2] - 0.25).abs() < 1e-6,
            "loop frame {f} must stay in [221, 441) using 22050 Hz, got {}",
            blk[f * 2]
        );
    }

    // Verify WAV stream also converts loop_start_s/loop_end_s using stream's own 22,050 Hz rate.
    let tmp = std::env::temp_dir().join(format!("zulvox_loop_22k_{}.wav", std::process::id()));
    std::fs::write(&tmp, encode_wav_pcm16(&clip)).expect("write 22k wav");
    let src = AudioStreamSource::open_wav(&tmp, true).expect("open 22k stream");
    let mut eng_s = AudioEngine::new("test", sr);
    eng_s.play_stream_with_options(
        src,
        "22k-stream",
        1.0,
        AudioBus::Music,
        AudioPlayOptions {
            bus: AudioBus::Music,
            loop_start_s: Some(0.01),
            loop_end_s: Some(0.02),
            ..AudioPlayOptions::default()
        },
    );
    let mut sblk = vec![0.0_f32; 700 * 2];
    eng_s.render_stereo_block(&mut sblk);
    for f in 0..221 {
        assert!((sblk[f * 2] - 0.5).abs() < 1e-3, "stream intro frame {f}");
    }
    for f in 221..700 {
        assert!(
            (sblk[f * 2] - 0.25).abs() < 1e-3,
            "stream loop frame {f} must stay in [221, 441), got {}",
            sblk[f * 2]
        );
    }

    // Verify sample indices take precedence over seconds when both are supplied,
    // and AudioStreamSource wraps + restart_voice seeks accurately across block boundaries.
    let ramp_samples: Vec<f32> = (0..100).map(|i| i as f32 / 100.0).collect();
    let ramp_clip = Arc::new(AudioClip {
        sample_rate: 22_050,
        channels: 1,
        samples: ramp_samples.clone(),
    });
    let tmp_ramp =
        std::env::temp_dir().join(format!("zulvox_stream_wrap_{}.wav", std::process::id()));
    std::fs::write(&tmp_ramp, encode_wav_pcm16(&ramp_clip)).expect("write ramp wav");
    let src_ramp = AudioStreamSource::open_wav(&tmp_ramp, true).expect("open ramp stream");
    let mut eng_ramp = AudioEngine::new("test", 22_050);
    let stream_vid = eng_ramp.play_stream_with_options(
        src_ramp,
        "ramp-stream",
        1.0,
        AudioBus::Music,
        AudioPlayOptions {
            bus: AudioBus::Music,
            loop_start_s: Some(0.99), // ignored in favor of loop_start_sample = 15
            loop_end_s: Some(0.99),   // ignored in favor of loop_end_sample = 45
            loop_start_sample: Some(15),
            loop_end_sample: Some(45),
            ..AudioPlayOptions::default()
        },
    );
    let mut s_out = Vec::new();
    for blk_frames in [23usize, 19, 31] {
        let mut b = vec![0.0_f32; blk_frames * 2];
        eng_ramp.render_stereo_block(&mut b);
        for f in 0..blk_frames {
            s_out.push(b[f * 2]);
        }
    }
    // 0..45 (45 frames) + 15..43 (28 frames) = 73 frames
    let mut exp_idx: Vec<usize> = (0..45).collect();
    exp_idx.extend(15..43);
    assert_eq!(s_out.len(), exp_idx.len());
    for (i, &val) in s_out.iter().enumerate() {
        let exp = ramp_samples[exp_idx[i]];
        assert!(
            (val - exp).abs() < 1e-3,
            "stream wrap frame {i}: expected {exp} (idx {}), got {val}",
            exp_idx[i]
        );
    }
    // restart_voice seeks stream voice back to loop_start_frame (15).
    eng_ramp.restart_voice(stream_vid);
    let mut seek_blk = vec![0.0_f32; 4 * 2];
    eng_ramp.render_stereo_block(&mut seek_blk);
    assert!(
        (seek_blk[0] - ramp_samples[15]).abs() < 1e-3,
        "expected stream restart_voice at frame 15 ({}), got {}",
        ramp_samples[15],
        seek_blk[0]
    );

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&tmp_ramp);
}

#[test]
fn adaptive_restart_on_active_and_zero_crossfade_snap() {
    // Stem A: constant 0.2. Stem B: ramp 0.0 -> 1.0 over 48,000 frames so frame 0 is ~0.0.
    let stem_a = Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples: vec![0.2_f32; 48_000],
    });
    let stem_b = Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples: (0..48_000).map(|i| i as f32 / 48_000.0).collect(),
    });

    let mut eng = AudioEngine::new("test", SAMPLE_RATE);
    let vid_a = eng.play_with_options(
        PlayRequest {
            clip: Arc::clone(&stem_a),
            label: "explore".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            ..AudioPlayOptions::default()
        },
    );
    let vid_b = eng.play_with_options(
        PlayRequest {
            clip: Arc::clone(&stem_b),
            label: "boss".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            ..AudioPlayOptions::default()
        },
    );

    // crossfade_beats == 0.0 -> immediate hard-cut snap without waiting for beat boundary.
    let ctrl = AdaptiveMusicController::new(
        120.0,
        4,
        0.0,
        1.0,
        "explore".to_string(),
        vec![
            AdaptiveStemState {
                name: "explore".to_string(),
                voice_id: vid_a,
                states: BTreeMap::from([("explore".to_string(), 1.0), ("boss".to_string(), 0.0)]),
                sync_mode: AdaptiveStemSyncMode::Continuous,
                current_gain: 1.0,
                start_gain: 1.0,
                target_gain: 1.0,
            },
            AdaptiveStemState {
                name: "boss".to_string(),
                voice_id: vid_b,
                states: BTreeMap::from([("explore".to_string(), 0.0), ("boss".to_string(), 1.0)]),
                sync_mode: AdaptiveStemSyncMode::RestartOnActive,
                current_gain: 0.0,
                start_gain: 0.0,
                target_gain: 0.0,
            },
        ],
    );
    eng.set_adaptive_music(Some(ctrl));

    // Advance 24,000 frames in "explore" state so stem_b would have reached 0.5 if not restarted.
    let mut blk = vec![0.0_f32; 24_000 * 2];
    eng.render_stereo_block(&mut blk);
    assert!((blk[0] - 0.2).abs() < 1e-6);

    // Trigger "boss" -> crossfadeBeats == 0 snaps immediately and restarts stem_b at frame 0.
    eng.set_adaptive_music_state("boss");
    assert_eq!(eng.status().adaptive_music_state.as_deref(), Some("boss"));

    let mut boss_blk = vec![0.0_f32; 16 * 2];
    eng.render_stereo_block(&mut boss_blk);
    assert!(
        boss_blk[0].abs() < 1e-5,
        "expected RestartOnActive stem to restart from frame 0 (~0.0), got {}",
        boss_blk[0]
    );
    assert!(
        (boss_blk[20] - 10.0 / 48_000.0).abs() < 1e-5,
        "expected frame 10 sample, got {}",
        boss_blk[20]
    );

    // Advance further then verify manual restart_adaptive_stem resets back to frame 0.
    let mut advance_blk = vec![0.0_f32; 10_000 * 2];
    eng.render_stereo_block(&mut advance_blk);
    assert!(advance_blk[0] > 1e-4);
    assert!(eng.restart_adaptive_stem("boss"));
    assert!(!eng.restart_adaptive_stem("missing"));
    eng.render_stereo_block(&mut boss_blk);
    assert!(
        boss_blk[0].abs() < 1e-5,
        "expected restart_adaptive_stem to reset to frame 0, got {}",
        boss_blk[0]
    );
}

#[test]
fn stop_non_persistent_and_stop_bus_respect_persistence_and_adaptive_music() {
    let backend = NullAudioBackend::new();
    let clip = Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples: vec![0.4_f32; 4_800],
    });

    let tmp = std::env::temp_dir().join(format!("zulvox_persist_{}.wav", std::process::id()));
    std::fs::write(&tmp, encode_wav_pcm16(&clip)).expect("write wav");

    let sfx_id = backend.play_with_options(
        PlayRequest {
            clip: Arc::clone(&clip),
            label: "sfx".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Sfx,
            persistent: false,
            ..AudioPlayOptions::default()
        },
    );
    let persistent_music_id = backend.play_with_options(
        PlayRequest {
            clip: Arc::clone(&clip),
            label: "bgm".to_string(),
            position: None,
            volume: 1.0,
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
    let non_persist_stream = AudioStreamSource::open_wav(&tmp, true).expect("open s1");
    let persist_stream = AudioStreamSource::open_wav(&tmp, true).expect("open s2");
    let s1_id = backend.play_stream_with_options(
        non_persist_stream,
        "scene-amb",
        1.0,
        AudioBus::Ambient,
        AudioPlayOptions {
            bus: AudioBus::Ambient,
            persistent: false,
            ..AudioPlayOptions::default()
        },
    );
    let s2_id = backend.play_stream_with_options(
        persist_stream,
        "persist-amb",
        1.0,
        AudioBus::Ambient,
        AudioPlayOptions {
            bus: AudioBus::Ambient,
            persistent: true,
            ..AudioPlayOptions::default()
        },
    );

    let ctrl = AdaptiveMusicController::new(
        120.0,
        4,
        0.0,
        1.0,
        "explore".to_string(),
        vec![AdaptiveStemState {
            name: "explore".to_string(),
            voice_id: persistent_music_id,
            states: BTreeMap::from([("explore".to_string(), 1.0)]),
            current_gain: 1.0,
            start_gain: 1.0,
            target_gain: 1.0,
            ..AdaptiveStemState::default()
        }],
    )
    .with_persistent(true);
    backend.set_adaptive_music(Some(ctrl));
    assert_eq!(backend.status().active_voices, 4);

    // stop_non_persistent stops sfx_id and s1_id, keeps persistent_music_id, s2_id, and persistent adaptive music.
    backend.stop_non_persistent();
    assert_eq!(backend.status().active_voices, 2);
    assert_eq!(
        backend.status().adaptive_music_state.as_deref(),
        Some("explore")
    );
    assert!(!backend.stop(sfx_id));
    assert!(!backend.stop(s1_id));

    // stop_bus(Music) clears persistent_music_id AND clears adaptive_music, leaving s2_id on Ambient.
    backend.stop_bus(AudioBus::Music);
    assert_eq!(backend.status().active_voices, 1);
    assert_eq!(backend.status().adaptive_music_state, None);

    // Non-persistent adaptive music is cleared by stop_non_persistent().
    let non_persist_ctrl =
        AdaptiveMusicController::new(120.0, 4, 0.0, 1.0, "cutscene".to_string(), vec![]);
    backend.set_adaptive_music(Some(non_persist_ctrl));
    assert_eq!(
        backend.status().adaptive_music_state.as_deref(),
        Some("cutscene")
    );
    backend.stop_non_persistent();
    assert_eq!(backend.status().adaptive_music_state, None);
    assert!(backend.stop(s2_id));

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn beat_boundary_restart_on_active_and_restart_voice_seeks_to_loop_start() {
    // 120 BPM = 2 beats/sec = 24,000 frames per beat at 48 kHz.
    let stem_a = Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples: vec![0.0_f32; 96_000],
    });
    // Ramp where frame `i` has value `i as f32 / 100_000.0`, with loop_start_sample = 500.
    let stem_b = Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples: (0..96_000).map(|i| i as f32 / 100_000.0).collect(),
    });

    let mut eng = AudioEngine::new("test", SAMPLE_RATE);
    let vid_a = eng.play_with_options(
        PlayRequest {
            clip: stem_a,
            label: "a".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            ..AudioPlayOptions::default()
        },
    );
    let vid_b = eng.play_with_options(
        PlayRequest {
            clip: stem_b,
            label: "b".to_string(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Music,
            loop_start_sample: Some(500),
            ..AudioPlayOptions::default()
        },
    );

    let ctrl = AdaptiveMusicController::new(
        120.0,
        4,
        1.0,
        1.0,
        "explore".to_string(),
        vec![
            AdaptiveStemState {
                name: "explore".to_string(),
                voice_id: vid_a,
                states: BTreeMap::from([("explore".to_string(), 1.0), ("boss".to_string(), 0.0)]),
                sync_mode: AdaptiveStemSyncMode::Continuous,
                current_gain: 1.0,
                start_gain: 1.0,
                target_gain: 1.0,
            },
            AdaptiveStemState {
                name: "boss".to_string(),
                voice_id: vid_b,
                states: BTreeMap::from([("explore".to_string(), 0.0), ("boss".to_string(), 1.0)]),
                sync_mode: AdaptiveStemSyncMode::RestartOnActive,
                current_gain: 0.0,
                start_gain: 0.0,
                target_gain: 0.0,
            },
        ],
    );
    eng.set_adaptive_music(Some(ctrl));

    // Render 12,000 frames (0.5 beat) in "explore" state.
    let mut blk = vec![0.0_f32; 12_000 * 2];
    eng.render_stereo_block(&mut blk);

    // Request "boss" with crossfade_beats = 1.0 -> queued until beat boundary.
    eng.set_adaptive_music_state("boss");
    assert_eq!(
        eng.status().adaptive_music_state.as_deref(),
        Some("explore")
    );

    // Render 6,000 frames (now at 0.75 beat) -> still silent on boss stem.
    let mut pre_beat = vec![0.0_f32; 6_000 * 2];
    eng.render_stereo_block(&mut pre_beat);
    assert_eq!(
        eng.status().adaptive_music_state.as_deref(),
        Some("explore")
    );
    assert!(pre_beat.iter().all(|&s| s == 0.0));

    // Render 24,000 frames (crosses beat 1.0 and completes 1-beat crossfade).
    let mut cross_beat = vec![0.0_f32; 24_000 * 2];
    eng.render_stereo_block(&mut cross_beat);
    assert_eq!(eng.status().adaptive_music_state.as_deref(), Some("boss"));
    // First frame of this block had RestartOnActive seek vid_b to loop_start_frame (500 -> 0.005).
    // At the end of cross_beat (24,000 frames later), stem_b gain is 1.0 and frame index is 500 + 24000 - 1 = 24499 (0.24499),
    // whereas without restart it would have been 18000 + 23999 = 41999 (0.41999).
    let last_sample = cross_beat[(24_000 - 1) * 2];
    assert!(
        (last_sample - 0.24499).abs() < 1e-4,
        "expected restarted frame ~0.24499, got {last_sample}"
    );
}
