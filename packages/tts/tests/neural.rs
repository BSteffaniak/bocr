//! Real synthesis with a downloaded voice. Run with:
//!
//! ```sh
//! BOCR_TEST_VOICE_DIR=/path/to/vits-piper-en_US-amy-low \
//!     cargo test -p bocr_tts --features neural-tts -- --ignored
//! ```

#![cfg(feature = "neural-tts")]

use std::path::PathBuf;
use std::time::Instant;

fn voice_dir() -> PathBuf {
    PathBuf::from(
        std::env::var_os("BOCR_TEST_VOICE_DIR")
            .expect("set BOCR_TEST_VOICE_DIR to a sherpa-onnx voice directory"),
    )
}

#[test]
#[ignore = "needs a downloaded voice in BOCR_TEST_VOICE_DIR"]
fn synthesizes_non_silent_audio_of_plausible_length() {
    let manifest = bocr_tts::inspect_voice_dir(&voice_dir()).unwrap();
    let mut engine = bocr_tts::load_voice(&manifest, 2).unwrap();
    let rate = engine.sample_rate();
    assert!((8_000..=48_000).contains(&rate), "sample rate {rate}");

    let text = "The quick brown fox jumps over the lazy dog, and then it reads a book.";
    let started = Instant::now();
    let samples = engine.synthesize(text, 1.0, 0).unwrap();
    let elapsed = started.elapsed();

    #[allow(clippy::cast_precision_loss)] // Test arithmetic on small counts.
    let secs = samples.len() as f64 / f64::from(rate);
    // ~14 words: natural speech is roughly 2-4 words per second.
    assert!((2.0..=10.0).contains(&secs), "duration {secs:.2}s");
    assert!(samples.iter().all(|s| s.is_finite()));
    #[allow(clippy::cast_precision_loss)]
    let rms =
        (samples.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>() / samples.len() as f64).sqrt();
    assert!(rms > 0.01, "rms {rms}");
    eprintln!(
        "synthesized {secs:.2}s at {rate} Hz in {elapsed:.2?} (RTF {:.3}), rms {rms:.3}",
        elapsed.as_secs_f64() / secs
    );

    // Faster speech is shorter; empty text is silent; bad speakers fail.
    let fast = engine.synthesize(text, 2.0, 0).unwrap();
    assert!(fast.len() < samples.len());
    assert!(engine.synthesize("  ", 1.0, 0).unwrap().is_empty());
    assert!(matches!(
        engine.synthesize(text, 1.0, 100_000),
        Err(bocr_tts::TtsError::InvalidSpeaker { .. })
    ));

    let pcm = bocr_tts::to_pcm16(&samples);
    assert_eq!(pcm.len(), samples.len());
}

/// Imports a real sherpa-onnx voice archive (e.g. `vits-piper-*.tar.bz2`).
#[test]
#[ignore = "needs a downloaded voice archive in BOCR_TEST_VOICE_ARCHIVE"]
fn imports_published_archive() {
    let archive = PathBuf::from(
        std::env::var_os("BOCR_TEST_VOICE_ARCHIVE").expect("set BOCR_TEST_VOICE_ARCHIVE"),
    );
    let dest = tempfile::tempdir().unwrap();
    let manifest = bocr_tts::import_voice_archive(&archive, dest.path()).unwrap();
    eprintln!("{manifest:#?}");
    assert!(manifest.model.is_file());
    let mut engine = bocr_tts::load_voice(&manifest, 2).unwrap();
    assert!(!engine.synthesize("Imported.", 1.0, 0).unwrap().is_empty());
}
