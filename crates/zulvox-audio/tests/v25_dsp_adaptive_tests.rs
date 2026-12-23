use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::sync::Arc;

use zulvox_audio::{
    AdaptiveMusicController, AdaptiveStemState, AudioAttenuation, AudioBus, AudioClip,
    AudioEngine, AudioPlayOptions, AudioStreamSource, BusDspConfig, PlayRequest, ReverbPreset,
    SAMPLE_RATE, SidechainDuckConfig, encode_wav_pcm16,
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
            },
        ],
    );
    eng.set_adaptive_music(Some(ctrl));
    assert_eq!(eng.status().adaptive_music_state.as_deref(), Some("explore"));

    eng.set_adaptive_music_state("sanctum");
    // Render 2 seconds (4 beats at 120 BPM) so quantized transition starts and completes.
    let mut blk = vec![0.0_f32; 4_800 * 2];
    for _ in 0..20 {
        eng.render_stereo_block(&mut blk);
    }
    assert_eq!(eng.status().adaptive_music_state.as_deref(), Some("sanctum"));
    assert!(rms(&blk) > 0.1, "expected streamed music output");

    let _ = std::fs::remove_file(&tmp);
}
