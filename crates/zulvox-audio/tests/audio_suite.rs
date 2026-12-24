use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use zulvox_audio::{
    AudioAttenuation, AudioBackend, AudioBus, AudioClip, AudioEngine, AudioPlayOptions,
    AudioStatus, CpalAudioBackend, Listener, NullAudioBackend, PlayRequest, SAMPLE_RATE, SynthSpec,
    Waveform, compute_spatial_attenuation, decode_wav, encode_wav_pcm16, list_presets,
    load_wav_file, preset_spec, synthesize, synthesize_to_wav_file,
};

fn channel_rms(stereo: &[f32], ch: usize) -> f32 {
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for frame in stereo.as_chunks::<2>().0 {
        let s = f64::from(frame[ch]);
        sum_sq += s * s;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt() as f32
    }
}

fn unique_temp_wav(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "zulvox-audio-{tag}-{}-{nanos}.wav",
        std::process::id()
    ))
}

#[test]
fn all_presets_are_deterministic_non_empty_and_bounded() {
    let expected = [
        "pickup",
        "unlock",
        "jump",
        "goal",
        "hit",
        "laser",
        "click",
        "footstep",
        "ambient-hum",
    ];
    let presets = list_presets();
    assert_eq!(presets, expected);

    for name in presets {
        let spec_a = preset_spec(name, 42).unwrap_or_else(|| panic!("missing preset {name}"));
        let spec_b = preset_spec(name, 42).unwrap();
        let clip_a = synthesize(&spec_a);
        let clip_b = synthesize(&spec_b);

        assert_eq!(clip_a.sample_rate, SAMPLE_RATE, "preset {name} sample rate");
        assert_eq!(clip_a.channels, 1, "preset {name} must be mono");
        assert!(
            !clip_a.samples.is_empty(),
            "preset {name} must be non-empty"
        );
        assert_eq!(
            clip_a.samples, clip_b.samples,
            "preset {name} deterministic"
        );
        assert!(clip_a.peak() > 0.05, "preset {name} peak too quiet");
        assert!(clip_a.peak() <= 1.0, "preset {name} peak exceeds 1.0");
        assert!(clip_a.rms() > 0.0, "preset {name} rms must be > 0");
        assert!(
            clip_a.samples.iter().all(|s| s.is_finite()),
            "preset {name} contains non-finite sample"
        );
    }

    assert!(preset_spec("does-not-exist", 1).is_none());

    // Different seeds must produce different noise waveforms.
    let hit_1 = synthesize(&preset_spec("hit", 1).unwrap());
    let hit_2 = synthesize(&preset_spec("hit", 2).unwrap());
    assert_ne!(hit_1.samples, hit_2.samples);
}

#[test]
fn wav_pcm16_roundtrip_float32_and_unknown_chunks() {
    let orig = synthesize(&preset_spec("pickup", 7).unwrap());
    let bytes = encode_wav_pcm16(&orig);
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[36..40], b"data");

    let decoded = decode_wav(&bytes).expect("decode PCM16 WAV");
    assert_eq!(decoded.sample_rate, orig.sample_rate);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.samples.len(), orig.samples.len());
    let max_err = orig
        .samples
        .iter()
        .zip(&decoded.samples)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1e-3, "max quantization error too high: {max_err}");

    // Build an IEEE float 32-bit stereo WAV with an unknown odd-sized chunk before data.
    let float_samples = [0.25_f32, -0.25, 0.5, -0.5];
    let junk_payload = b"ODD";
    let data_bytes_len = (float_samples.len() * 4) as u32;
    let riff_size = 4 + (8 + 16) + (8 + 4) + (8 + data_bytes_len);
    let mut f32_wav = Vec::new();
    f32_wav.extend_from_slice(b"RIFF");
    f32_wav.extend_from_slice(&riff_size.to_le_bytes());
    f32_wav.extend_from_slice(b"WAVE");
    f32_wav.extend_from_slice(b"fmt ");
    f32_wav.extend_from_slice(&16u32.to_le_bytes());
    f32_wav.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    f32_wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
    f32_wav.extend_from_slice(&44_100u32.to_le_bytes());
    f32_wav.extend_from_slice(&(44_100u32 * 8).to_le_bytes());
    f32_wav.extend_from_slice(&8u16.to_le_bytes());
    f32_wav.extend_from_slice(&32u16.to_le_bytes());
    f32_wav.extend_from_slice(b"JUNK");
    f32_wav.extend_from_slice(&(junk_payload.len() as u32).to_le_bytes());
    f32_wav.extend_from_slice(junk_payload);
    f32_wav.push(0); // word-align pad byte
    f32_wav.extend_from_slice(b"data");
    f32_wav.extend_from_slice(&data_bytes_len.to_le_bytes());
    for s in float_samples {
        f32_wav.extend_from_slice(&s.to_le_bytes());
    }

    let decoded_f32 = decode_wav(&f32_wav).expect("decode IEEE float32 WAV");
    assert_eq!(decoded_f32.sample_rate, 44_100);
    assert_eq!(decoded_f32.channels, 2);
    assert_eq!(decoded_f32.samples, float_samples);
    let mono = decoded_f32.to_mono();
    assert_eq!(mono.channels, 1);
    assert_eq!(mono.samples, vec![0.0, 0.0]);
}

#[test]
fn synthesize_to_wav_file_writes_matching_sha256_and_loads_back() {
    let spec = SynthSpec {
        waveform: Waveform::Triangle,
        freq_hz: 330.0,
        freq_end_hz: Some(660.0),
        duration_s: 0.15,
        seed: 99,
        ..SynthSpec::default()
    };
    let path = unique_temp_wav("report");
    let report = synthesize_to_wav_file(&spec, &path).expect("write synth wav");
    let disk_bytes = std::fs::read(&path).expect("read written wav");
    let expected_sha = hex::encode(Sha256::digest(&disk_bytes));
    let loaded = load_wav_file(&path).expect("load written wav");
    let _ = std::fs::remove_file(&path);

    assert_eq!(report.sample_rate, spec.sample_rate);
    assert_eq!(report.frames, loaded.samples.len());
    assert_eq!(report.bytes, disk_bytes.len());
    assert_eq!(report.sha256, expected_sha);
    assert!(report.peak > 0.0 && report.peak <= 1.0);
    assert!(report.rms > 0.0);
    assert!((report.duration_s - 0.15).abs() < 1e-3);
}

#[test]
fn spatial_mixer_pans_left_right_and_attenuates_with_distance() {
    let tone = Arc::new(AudioClip {
        sample_rate: 24_000, // Exercises linear resampling to 48 kHz.
        channels: 1,
        samples: (0..2400)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 24_000.0).sin() * 0.8)
            .collect(),
    });

    let render_at = |pos: [f32; 3]| -> Vec<f32> {
        let mut engine = AudioEngine::new("test", SAMPLE_RATE);
        engine.set_listener(Listener {
            position: [0.0, 0.0, 0.0],
            right: [1.0, 0.0, 0.0],
        });
        engine.play(PlayRequest {
            clip: Arc::clone(&tone),
            label: "tone".into(),
            position: Some(pos),
            volume: 1.0,
            spatial: true,
            looped: false,
            max_distance: 20.0,
        });
        let mut out = vec![0.0_f32; 2048 * 2];
        engine.render_stereo_block(&mut out);
        out
    };

    let left = render_at([-5.0, 0.0, 0.0]);
    assert!(channel_rms(&left, 0) > 0.2);
    assert!(channel_rms(&left, 1) < 1e-4);

    let right = render_at([5.0, 0.0, 0.0]);
    assert!(channel_rms(&right, 1) > 0.2);
    assert!(channel_rms(&right, 0) < 1e-4);

    let near = render_at([2.0, 0.0, 0.0]);
    let far = render_at([14.0, 0.0, 0.0]);
    assert!(channel_rms(&near, 1) > channel_rms(&far, 1) * 2.0);

    let beyond = render_at([25.0, 0.0, 0.0]);
    assert_eq!(channel_rms(&beyond, 0), 0.0);
    assert_eq!(channel_rms(&beyond, 1), 0.0);
}

#[test]
fn null_backend_controls_and_status_tracking() {
    let backend = NullAudioBackend::new();
    let clip = Arc::new(synthesize(&preset_spec("ambient-hum", 1).unwrap()));

    let voice_id = backend.play(PlayRequest {
        clip,
        label: "ambient-hum".into(),
        position: None,
        volume: 0.8,
        spatial: false,
        looped: true,
        max_distance: 20.0,
    });
    let st = backend.status();
    assert_eq!(st.backend, "null");
    assert_eq!(st.sample_rate, SAMPLE_RATE);
    assert_eq!(st.active_voices, 1);
    assert_eq!(st.total_played, 1);
    assert_eq!(st.recent_labels, vec!["ambient-hum"]);

    // Advance past ambient-hum's 0.15s attack + 0.15s decay into the flat sustain plateau.
    let mut warmup = vec![0.0_f32; 16_384 * 2];
    backend.render_block(&mut warmup);

    let mut full = vec![0.0_f32; 1024 * 2];
    backend.set_master_volume(1.0);
    backend.render_block(&mut full);
    let rms_full = channel_rms(&full, 0);
    assert!(rms_full > 0.0);

    let mut quiet = vec![0.0_f32; 1024 * 2];
    backend.set_master_volume(0.25);
    backend.render_block(&mut quiet);
    let rms_quiet = channel_rms(&quiet, 0);
    assert!(
        (rms_quiet / rms_full - 0.25).abs() < 0.05,
        "expected ~0.25x amplitude, got {rms_quiet}/{rms_full}"
    );

    let mut muted = vec![0.0_f32; 1024 * 2];
    backend.set_muted(true);
    backend.render_block(&mut muted);
    assert!(muted.iter().all(|&s| s == 0.0));
    assert!(backend.status().muted);

    assert!(backend.stop(voice_id));
    assert!(!backend.stop(voice_id));
    assert_eq!(backend.status().active_voices, 0);
}

#[test]
fn cpal_try_new_and_new_or_null_never_panic() {
    let _ = CpalAudioBackend::try_new();
    let fallback = CpalAudioBackend::new_or_null();
    let status = fallback.status();
    assert!(status.backend == "cpal" || status.backend == "null");
    assert!(status.sample_rate > 0);
}

fn constant_mono_clip(value: f32, frames: usize) -> Arc<AudioClip> {
    Arc::new(AudioClip {
        sample_rate: SAMPLE_RATE,
        channels: 1,
        samples: vec![value; frames],
    })
}

fn render_constant_with_options(
    engine: &mut AudioEngine,
    opts: AudioPlayOptions,
    pos: Option<[f32; 3]>,
    max_distance: f32,
) -> Vec<f32> {
    let clip = constant_mono_clip(0.8, 256);
    let id = engine.play_with_options(
        PlayRequest {
            clip,
            label: "const".into(),
            position: pos,
            volume: 1.0,
            spatial: pos.is_some(),
            looped: false,
            max_distance,
        },
        opts,
    );
    let mut out = vec![0.0_f32; 64 * 2];
    engine.render_stereo_block(&mut out);
    engine.stop(id);
    out
}

#[test]
fn audio_play_options_default_matches_spec() {
    let opts = AudioPlayOptions::default();
    assert_eq!(opts.bus, AudioBus::Sfx);
    assert_eq!(opts.attenuation, AudioAttenuation::Linear);
    assert_eq!(opts.ref_distance, 1.0);
    assert_eq!(opts.rolloff, 1.0);
}

#[test]
fn bus_volumes_mutes_and_master_non_double_scaling() {
    let mut engine = AudioEngine::new("test", SAMPLE_RATE);

    // Master bus updates master_volume and muted directly and NEVER double-scales.
    engine.set_bus_volume(AudioBus::Master, 0.5);
    assert!((engine.bus_volume(AudioBus::Master) - 0.5).abs() < 1e-6);
    assert!((engine.status().master_volume - 0.5).abs() < 1e-6);

    let master_out = render_constant_with_options(
        &mut engine,
        AudioPlayOptions {
            bus: AudioBus::Master,
            ..AudioPlayOptions::default()
        },
        None,
        20.0,
    );
    // Expected sample: 0.8 * 0.5 = 0.4 (not 0.8 * 0.5 * 0.5 = 0.2).
    assert!(
        (master_out[0] - 0.4).abs() < 1e-5,
        "Master bus must not double-scale; got {}",
        master_out[0]
    );

    // Non-master bus multiplies master_effective * bus_effective * voice.volume.
    engine.set_bus_volume(AudioBus::Music, 0.5);
    let music_out = render_constant_with_options(
        &mut engine,
        AudioPlayOptions {
            bus: AudioBus::Music,
            ..AudioPlayOptions::default()
        },
        None,
        20.0,
    );
    // Expected sample: 0.8 * 0.5 (master) * 0.5 (music) = 0.2.
    assert!(
        (music_out[0] - 0.2).abs() < 1e-5,
        "expected 0.2 for master(0.5)*music(0.5)*0.8, got {}",
        music_out[0]
    );

    // Muting Music silences Music while Sfx/Ambient/Ui remain audible.
    engine.set_bus_muted(AudioBus::Music, true);
    assert!(engine.is_bus_muted(AudioBus::Music));
    assert!(!engine.is_bus_muted(AudioBus::Sfx));

    let muted_music = render_constant_with_options(
        &mut engine,
        AudioPlayOptions {
            bus: AudioBus::Music,
            ..AudioPlayOptions::default()
        },
        None,
        20.0,
    );
    assert!(muted_music.iter().all(|&s| s == 0.0));

    engine.set_bus_volume(AudioBus::Ambient, 0.75);
    let ambient_out = render_constant_with_options(
        &mut engine,
        AudioPlayOptions {
            bus: AudioBus::Ambient,
            ..AudioPlayOptions::default()
        },
        None,
        20.0,
    );
    assert!((ambient_out[0] - 0.8 * 0.5 * 0.75).abs() < 1e-5);

    engine.set_bus_volume(AudioBus::Ui, 0.25);
    let ui_out = render_constant_with_options(
        &mut engine,
        AudioPlayOptions {
            bus: AudioBus::Ui,
            ..AudioPlayOptions::default()
        },
        None,
        20.0,
    );
    assert!((ui_out[0] - 0.8 * 0.5 * 0.25).abs() < 1e-5);

    // Muting Master mutes all buses (including Master and Ui).
    engine.set_bus_muted(AudioBus::Master, true);
    assert!(engine.is_bus_muted(AudioBus::Master));
    assert!(engine.status().muted);
    let muted_ui = render_constant_with_options(
        &mut engine,
        AudioPlayOptions {
            bus: AudioBus::Ui,
            ..AudioPlayOptions::default()
        },
        None,
        20.0,
    );
    assert!(muted_ui.iter().all(|&s| s == 0.0));

    // Unmuting via set_muted(false) updates Master bus state cleanly.
    engine.set_muted(false);
    assert!(!engine.is_bus_muted(AudioBus::Master));
    // Non-finite or out-of-range bus volume is sanitized.
    engine.set_bus_volume(AudioBus::Sfx, 1.5);
    assert_eq!(engine.bus_volume(AudioBus::Sfx), 1.0);
    engine.set_bus_volume(AudioBus::Sfx, -0.5);
    assert_eq!(engine.bus_volume(AudioBus::Sfx), 0.0);
    engine.set_bus_volume(AudioBus::Sfx, f32::NAN);
    assert_eq!(engine.bus_volume(AudioBus::Sfx), 0.0);
}

#[test]
fn null_backend_forwards_bus_controls_and_play_with_options() {
    let backend = NullAudioBackend::new();
    let clip = constant_mono_clip(0.5, 512);

    backend.set_bus_volume(AudioBus::Master, 0.8);
    backend.set_bus_volume(AudioBus::Ui, 0.5);
    backend.set_bus_muted(AudioBus::Ambient, true);

    let id = backend.play_with_options(
        PlayRequest {
            clip,
            label: "ui-chime".into(),
            position: None,
            volume: 1.0,
            spatial: false,
            looped: false,
            max_distance: 20.0,
        },
        AudioPlayOptions {
            bus: AudioBus::Ui,
            attenuation: AudioAttenuation::Inverse,
            ref_distance: 2.0,
            rolloff: 1.5,
            ..AudioPlayOptions::default()
        },
    );

    let st = backend.status();
    assert_eq!(st.active_voices, 1);
    assert!((st.master_volume - 0.8).abs() < 1e-6);
    assert_eq!(st.bus_volumes.get(&AudioBus::Master).copied(), Some(0.8));
    assert_eq!(st.bus_volumes.get(&AudioBus::Ui).copied(), Some(0.5));
    assert_eq!(st.bus_muted.get(&AudioBus::Ambient).copied(), Some(true));

    let mut out = vec![0.0_f32; 32 * 2];
    backend.render_block(&mut out);
    // 0.5 * 0.8 * 0.5 = 0.2
    assert!((out[0] - 0.2).abs() < 1e-5);
    assert!((out[1] - 0.2).abs() < 1e-5);

    assert!(backend.stop(id));
}

#[test]
fn audio_status_serialization_roundtrip_and_backward_compat() {
    let backend = NullAudioBackend::new();
    backend.set_bus_volume(AudioBus::Music, 0.4);
    backend.set_bus_muted(AudioBus::Sfx, true);

    let status = backend.status();
    let json = serde_json::to_string(&status).expect("serialize AudioStatus");
    assert!(json.contains("\"busVolumes\""));
    assert!(json.contains("\"busMuted\""));

    let decoded: AudioStatus = serde_json::from_str(&json).expect("deserialize AudioStatus");
    assert_eq!(decoded, status);

    // Legacy JSON without busVolumes / busMuted must deserialize cleanly via #[serde(default)].
    let legacy_json = r#"{
        "backend": "null",
        "sampleRate": 48000,
        "activeVoices": 0,
        "masterVolume": 0.9,
        "muted": false,
        "totalPlayed": 3,
        "recentLabels": ["pickup"]
    }"#;
    let legacy: AudioStatus =
        serde_json::from_str(legacy_json).expect("deserialize legacy AudioStatus");
    assert_eq!(legacy.master_volume, 0.9);
    assert!(legacy.bus_volumes.is_empty());
    assert!(legacy.bus_muted.is_empty());
}

#[test]
fn spatial_attenuation_curves_and_edge_cases() {
    // 1. dist <= ref_d -> 1.0, dist >= max_d -> 0.0 for all models.
    for model in [
        AudioAttenuation::Linear,
        AudioAttenuation::Inverse,
        AudioAttenuation::Exponential,
    ] {
        assert_eq!(compute_spatial_attenuation(0.0, 2.0, 20.0, 1.0, model), 1.0);
        assert_eq!(compute_spatial_attenuation(2.0, 2.0, 20.0, 1.0, model), 1.0);
        assert_eq!(
            compute_spatial_attenuation(20.0, 2.0, 20.0, 1.0, model),
            0.0
        );
        assert_eq!(
            compute_spatial_attenuation(30.0, 2.0, 20.0, 1.0, model),
            0.0
        );
    }

    // 2. Exact formula spot-checks at dist = 10.0, ref_d = 2.0, max_d = 20.0, rolloff = 2.0.
    let u = (10.0_f32 - 2.0) / (20.0 - 2.0);
    let taper = 1.0 - u * u;
    let lin = compute_spatial_attenuation(10.0, 2.0, 20.0, 2.0, AudioAttenuation::Linear);
    assert!((lin - (1.0 - u)).abs() < 1e-6);

    let inv = compute_spatial_attenuation(10.0, 2.0, 20.0, 2.0, AudioAttenuation::Inverse);
    let expected_inv = (2.0_f32 / (2.0 + 2.0 * (10.0 - 2.0))) * taper;
    assert!((inv - expected_inv).abs() < 1e-6);

    let exp = compute_spatial_attenuation(10.0, 2.0, 20.0, 2.0, AudioAttenuation::Exponential);
    let expected_exp = (10.0_f32 / 2.0).powf(-2.0) * taper;
    assert!((exp - expected_exp).abs() < 1e-6);

    // Inverse & Exponential drop faster initially than Linear at rolloff = 2.0.
    assert!(inv < lin);
    assert!(exp < lin);

    // 3. rolloff == 0.0 -> Inverse and Exponential reduce to taper, Linear unaffected.
    let lin_r0 = compute_spatial_attenuation(10.0, 2.0, 20.0, 0.0, AudioAttenuation::Linear);
    let inv_r0 = compute_spatial_attenuation(10.0, 2.0, 20.0, 0.0, AudioAttenuation::Inverse);
    let exp_r0 = compute_spatial_attenuation(10.0, 2.0, 20.0, 0.0, AudioAttenuation::Exponential);
    assert!((lin_r0 - (1.0 - u)).abs() < 1e-6);
    assert!((inv_r0 - taper).abs() < 1e-6);
    assert!((exp_r0 - taper).abs() < 1e-6);

    // 4. ref_distance >= max_distance clamps ref_d = max_d * 0.999 safely without NaN/div-by-zero.
    for model in [
        AudioAttenuation::Linear,
        AudioAttenuation::Inverse,
        AudioAttenuation::Exponential,
    ] {
        let clamped_inside = compute_spatial_attenuation(9.98, 15.0, 10.0, 1.0, model);
        assert_eq!(clamped_inside, 1.0);

        let clamped_between = compute_spatial_attenuation(9.995, 15.0, 10.0, 1.0, model);
        assert!(clamped_between.is_finite() && (0.0..=1.0).contains(&clamped_between));

        let clamped_outside = compute_spatial_attenuation(10.0, 15.0, 10.0, 1.0, model);
        assert_eq!(clamped_outside, 0.0);
    }

    // 5. Engine rendering exercises attenuation model per voice.
    let mut engine = AudioEngine::new("test", SAMPLE_RATE);
    engine.set_listener(Listener {
        position: [0.0, 0.0, 0.0],
        right: [1.0, 0.0, 0.0],
    });
    let lin_out = render_constant_with_options(
        &mut engine,
        AudioPlayOptions {
            bus: AudioBus::Sfx,
            attenuation: AudioAttenuation::Linear,
            ref_distance: 2.0,
            rolloff: 2.0,
            ..AudioPlayOptions::default()
        },
        Some([0.0, 0.0, 10.0]),
        20.0,
    );
    let exp_out = render_constant_with_options(
        &mut engine,
        AudioPlayOptions {
            bus: AudioBus::Sfx,
            attenuation: AudioAttenuation::Exponential,
            ref_distance: 2.0,
            rolloff: 2.0,
            ..AudioPlayOptions::default()
        },
        Some([0.0, 0.0, 10.0]),
        20.0,
    );
    assert!(channel_rms(&lin_out, 0) > channel_rms(&exp_out, 0) * 2.0);
}
