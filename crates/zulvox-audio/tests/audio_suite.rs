use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use zulvox_audio::{
    AudioBackend, AudioClip, AudioEngine, CpalAudioBackend, Listener, NullAudioBackend,
    PlayRequest, SAMPLE_RATE, SynthSpec, Waveform, decode_wav, encode_wav_pcm16, list_presets,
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
