#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Text-to-speech engine abstraction and on-device neural voices for bocr.
//!
//! The Android app plays speech through one of two engines: the system
//! `TextToSpeech` (pure Kotlin) or the on-device neural engine provided here.
//! This crate owns:
//!
//! * voice packs: recognizing sherpa-onnx voice directory layouts
//!   ([`inspect_voice_dir`]) and importing user-provided archives
//!   ([`import_voice_archive`]);
//! * text preparation ([`chunk_text`]) and sample conversion ([`to_pcm16`]);
//! * synthesis ([`load_voice`] / [`SpeechEngine`]) through sherpa-onnx, behind
//!   the `neural-tts` cargo feature.

mod archive;
mod chunk;
#[cfg(feature = "neural-tts")]
mod sherpa;
mod voice;

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

pub use archive::import_voice_archive;
pub use chunk::chunk_text;
pub use voice::{VoiceManifest, inspect_voice_dir};

/// Errors from voice inspection, import and synthesis.
#[derive(Debug, thiserror::Error)]
pub enum TtsError {
    /// The crate was built without the `neural-tts` feature (or the target has
    /// no neural engine).
    #[error("neural TTS is not available in this build")]
    Unsupported,
    /// The voice directory or archive is not a usable voice.
    #[error("invalid voice: {reason}")]
    InvalidVoice {
        /// Human-readable explanation.
        reason: String,
    },
    /// An imported voice with the same name already exists.
    #[error("voice already exists: {}", path.display())]
    AlreadyExists {
        /// The existing voice directory.
        path: PathBuf,
    },
    /// The requested speaker id is not provided by the voice.
    #[error("speaker {speaker} out of range (voice has {speakers})")]
    InvalidSpeaker {
        /// Requested speaker id.
        speaker: u32,
        /// Number of speakers of the voice.
        speakers: u32,
    },
    /// Filesystem error.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The synthesis engine failed.
    #[error("TTS engine error: {0}")]
    Engine(String),
}

impl TtsError {
    pub(crate) fn invalid(reason: impl Into<String>) -> Self {
        Self::InvalidVoice {
            reason: reason.into(),
        }
    }
}

/// Neural voice model family (sherpa-onnx naming).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VoiceKind {
    /// VITS models, including Piper voices (`vits-piper-*`).
    Vits,
    /// Kokoro models (`kokoro-*`, with `voices.bin`).
    Kokoro,
    /// Matcha acoustic model plus a separate vocoder (`matcha-*`).
    Matcha,
}

impl VoiceKind {
    /// Stable lowercase name: `"vits"`, `"kokoro"` or `"matcha"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vits => "vits",
            Self::Kokoro => "kokoro",
            Self::Matcha => "matcha",
        }
    }
}

impl fmt::Display for VoiceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VoiceKind {
    type Err = TtsError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "vits" => Ok(Self::Vits),
            "kokoro" => Ok(Self::Kokoro),
            "matcha" => Ok(Self::Matcha),
            other => Err(TtsError::invalid(format!("unknown voice kind {other:?}"))),
        }
    }
}

/// A loaded speech synthesizer.
pub trait SpeechEngine: Send {
    /// Output sample rate in Hz.
    fn sample_rate(&self) -> u32;

    /// Synthesizes `text` into mono f32 samples in `-1..=1`.
    ///
    /// `speed` is clamped to `0.5..=2.0` (1.0 = natural). `speaker` selects
    /// the speaker of multi-speaker voices (0 for single-speaker voices).
    /// Empty or whitespace-only text yields no samples.
    ///
    /// # Errors
    ///
    /// * [`TtsError::InvalidSpeaker`] if `speaker` is out of range
    /// * [`TtsError::Engine`] if synthesis fails
    fn synthesize(&mut self, text: &str, speed: f32, speaker: u32) -> Result<Vec<f32>, TtsError>;
}

/// Loads a neural voice for synthesis.
///
/// `threads` is the onnxruntime intra-op thread count; 0 picks a default
/// (available parallelism, at most 4).
///
/// # Errors
///
/// * [`TtsError::Unsupported`] if built without the `neural-tts` feature
/// * [`TtsError::InvalidVoice`] if a required model file is missing or empty
/// * [`TtsError::Engine`] if sherpa-onnx rejects the model
pub fn load_voice(
    manifest: &VoiceManifest,
    threads: u32,
) -> Result<Box<dyn SpeechEngine>, TtsError> {
    #[cfg(feature = "neural-tts")]
    {
        sherpa::load(manifest, threads)
    }
    #[cfg(not(feature = "neural-tts"))]
    {
        let _ = (manifest, threads);
        Err(TtsError::Unsupported)
    }
}

/// Whether this build can load neural voices ([`load_voice`] is not
/// [`TtsError::Unsupported`]).
#[must_use]
pub const fn neural_tts_available() -> bool {
    cfg!(feature = "neural-tts")
}

/// Converts f32 samples to signed 16-bit PCM, clipping to `-1..=1` (NaN
/// becomes silence).
#[must_use]
pub fn to_pcm16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&sample| {
            let clipped = if sample.is_nan() {
                0.0
            } else {
                sample.clamp(-1.0, 1.0)
            };
            // In range after clamping, so the cast cannot truncate.
            #[allow(clippy::cast_possible_truncation)]
            let value = (clipped * f32::from(i16::MAX)).round() as i16;
            value
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm16_clips_and_scales() {
        let pcm = to_pcm16(&[0.0, 1.0, -1.0, 2.5, -7.0, 0.5, f32::NAN, f32::INFINITY]);
        assert_eq!(pcm, vec![0, 32767, -32767, 32767, -32767, 16384, 0, 32767]);
    }

    #[test]
    fn voice_kind_round_trips() {
        for kind in [VoiceKind::Vits, VoiceKind::Kokoro, VoiceKind::Matcha] {
            assert_eq!(kind.as_str().parse::<VoiceKind>().unwrap(), kind);
            assert_eq!(kind.to_string(), kind.as_str());
        }
        assert!("piper".parse::<VoiceKind>().is_err());
    }

    #[cfg(not(feature = "neural-tts"))]
    #[test]
    fn load_voice_without_feature_is_unsupported() {
        let manifest = VoiceManifest {
            name: "x".into(),
            kind: VoiceKind::Vits,
            dir: PathBuf::from("/nonexistent"),
            model: PathBuf::from("/nonexistent/m.onnx"),
            tokens: PathBuf::from("/nonexistent/tokens.txt"),
            data_dir: None,
            voices: None,
            lexicon: None,
            vocoder: None,
            speakers: 1,
            sample_rate: None,
        };
        assert!(matches!(
            load_voice(&manifest, 1),
            Err(TtsError::Unsupported)
        ));
        assert!(!neural_tts_available());
    }
}
