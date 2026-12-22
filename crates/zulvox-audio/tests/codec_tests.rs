use std::path::PathBuf;
use std::sync::Arc;

use sha2::{Digest, Sha256};
use zulvox_audio::{
    AudioEngine, AudioError, AudioFormat, PlayRequest, SAMPLE_RATE, decode_audio, decode_mp3,
    decode_ogg, detect_audio_format, inspect_audio_file, is_supported_audio_extension,
    load_audio_file,
};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn sha256_f32_slice(samples: &[f32]) -> String {
    let mut h = Sha256::new();
    for &s in samples {
        h.update(s.to_le_bytes());
    }
    hex::encode(h.finalize())
}

#[test]
fn decodes_ogg_and_mp3_fixtures_with_and_without_hints() {
    let ogg_path = fixture_path("tone_440.ogg");
    let mp3_path = fixture_path("tone_440.mp3");
    let ogg_bytes = std::fs::read(&ogg_path).expect("read ogg fixture");
    let mp3_bytes = std::fs::read(&mp3_path).expect("read mp3 fixture");

    assert!(is_supported_audio_extension("assets/ambient.OGG"));
    assert!(is_supported_audio_extension("assets/chime.mp3"));
    assert!(is_supported_audio_extension("assets/track.oga"));
    assert!(is_supported_audio_extension("assets/hit.wav"));
    assert!(!is_supported_audio_extension("assets/model.glb"));

    assert_eq!(
        detect_audio_format(&ogg_bytes, None),
        Some(AudioFormat::Ogg)
    );
    assert_eq!(
        detect_audio_format(&mp3_bytes, None),
        Some(AudioFormat::Mp3)
    );

    let ogg_direct = decode_ogg(&ogg_bytes).expect("decode_ogg");
    let ogg_auto = decode_audio(&ogg_bytes, None).expect("decode_audio ogg");
    let ogg_file = load_audio_file(&ogg_path).expect("load_audio_file ogg");
    assert_eq!(ogg_direct, ogg_auto);
    assert_eq!(ogg_direct, ogg_file);
    assert_eq!(ogg_direct.sample_rate, 48_000);
    assert_eq!(ogg_direct.channels, 1);
    assert!((ogg_direct.duration_s() - 0.25).abs() < 0.05);
    assert!(ogg_direct.peak() > 0.1);
    assert!(ogg_direct.rms() > 0.05);
    assert!(ogg_direct.samples.iter().all(|s| s.is_finite()));

    let mp3_direct = decode_mp3(&mp3_bytes).expect("decode_mp3");
    let mp3_auto = decode_audio(&mp3_bytes, None).expect("decode_audio mp3");
    let mp3_file = load_audio_file(&mp3_path).expect("load_audio_file mp3");
    assert_eq!(mp3_direct, mp3_auto);
    assert_eq!(mp3_direct, mp3_file);
    assert_eq!(mp3_direct.sample_rate, 48_000);
    assert_eq!(mp3_direct.channels, 2);
    assert!((mp3_direct.duration_s() - 0.25).abs() < 0.08);
    assert!(mp3_direct.peak() > 0.1);
    assert!(mp3_direct.rms() > 0.05);
    assert!(mp3_direct.samples.iter().all(|s| s.is_finite()));

    let ogg_info = inspect_audio_file(&ogg_path).expect("inspect ogg");
    assert_eq!(ogg_info.format, AudioFormat::Ogg);
    assert_eq!(ogg_info.sample_rate, 48_000);
    assert!(ogg_info.frames > 0);
    assert_eq!(ogg_info.sha256.len(), 64);

    let mp3_info = inspect_audio_file(&mp3_path).expect("inspect mp3");
    assert_eq!(mp3_info.format, AudioFormat::Mp3);
    assert_eq!(mp3_info.channels, 2);
    assert!(mp3_info.frames > 0);
}

#[test]
fn compressed_clips_mix_deterministically() {
    let ogg = Arc::new(load_audio_file(&fixture_path("tone_440.ogg")).expect("load ogg"));
    let mp3 = Arc::new(load_audio_file(&fixture_path("tone_440.mp3")).expect("load mp3"));

    let run = || {
        let mut eng = AudioEngine::new("null", SAMPLE_RATE);
        eng.play(PlayRequest {
            clip: Arc::clone(&ogg),
            label: "bgm".into(),
            position: None,
            volume: 0.5,
            spatial: false,
            looped: true,
            max_distance: 20.0,
        });
        eng.play(PlayRequest {
            clip: Arc::clone(&mp3),
            label: "chime".into(),
            position: Some([1.0, 0.0, 0.0]),
            volume: 0.6,
            spatial: true,
            looped: false,
            max_distance: 20.0,
        });
        let mut block = vec![0.0_f32; 4096 * 2];
        eng.render_stereo_block(&mut block);
        block
    };

    let a = run();
    let b = run();
    assert_eq!(sha256_f32_slice(&a), sha256_f32_slice(&b));
    let peak = a.iter().fold(0.0_f32, |m, s| m.max(s.abs()));
    assert!(peak > 0.05, "mixed stereo peak too quiet: {peak}");
}

#[test]
fn rejects_corrupt_and_unsupported_audio_cleanly() {
    let err_ogg = decode_ogg(b"OggS\x00\x02garbage-not-vorbis").expect_err("corrupt ogg");
    assert!(matches!(
        err_ogg,
        AudioError::InvalidAudio { format: "ogg", .. }
    ));

    let err_mp3 = decode_mp3(b"ID3\x03\x00\x00\x00\x00\x00\x00garbage").expect_err("corrupt mp3");
    assert!(matches!(
        err_mp3,
        AudioError::InvalidAudio { format: "mp3", .. }
    ));

    let err_empty = decode_ogg(b"").expect_err("empty ogg");
    assert!(matches!(
        err_empty,
        AudioError::InvalidAudio { format: "ogg", .. }
    ));

    let err_unk = decode_audio(b"NOTAUDIO1234", Some("flac")).expect_err("unsupported");
    assert!(matches!(err_unk, AudioError::UnsupportedFormat(_)));
}
