//! Recognizing sherpa-onnx voice directory layouts.

use std::fs;
use std::path::{Path, PathBuf};

use crate::{TtsError, VoiceKind};

/// Bytes per speaker in a Kokoro `voices.bin` (`f32[510][1][256]`).
const KOKORO_SPEAKER_BYTES: u64 = 510 * 256 * 4;

/// A recognized voice directory. All paths are absolute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceManifest {
    /// Voice name (the directory name, e.g. `vits-piper-en_US-amy-low`).
    pub name: String,
    /// Model family.
    pub kind: VoiceKind,
    /// The voice directory.
    pub dir: PathBuf,
    /// The model (`.onnx`; the acoustic model for Matcha).
    pub model: PathBuf,
    /// `tokens.txt`.
    pub tokens: PathBuf,
    /// `espeak-ng-data` directory, if the voice phonemizes with espeak-ng.
    pub data_dir: Option<PathBuf>,
    /// Kokoro `voices.bin` (style vectors).
    pub voices: Option<PathBuf>,
    /// Lexicon file, if the voice uses one.
    pub lexicon: Option<PathBuf>,
    /// Matcha vocoder model (e.g. `vocos-22khz-univ.onnx`).
    pub vocoder: Option<PathBuf>,
    /// Number of speakers (best effort from metadata; at least 1).
    pub speakers: u32,
    /// Output sample rate if known from metadata without loading the model.
    pub sample_rate: Option<u32>,
}

/// Recognizes a voice directory laid out like sherpa-onnx's published TTS
/// model archives, without loading the model.
///
/// Recognized layouts (`tokens.txt` is always required):
///
/// * **Kokoro**: `voices.bin` + one model `.onnx` (`model.onnx` preferred),
///   optional `espeak-ng-data/`, optional `lexicon*.txt`.
/// * **Matcha**: an acoustic model `.onnx` + a vocoder `.onnx` whose name
///   contains `vocos`, `hifigan` or `vocoder`; optional `espeak-ng-data/` /
///   `lexicon.txt`.
/// * **VITS / Piper**: one model `.onnx` (a `<model>.onnx.json` Piper config
///   supplies sample rate and speaker count), `espeak-ng-data/` and/or
///   `lexicon.txt`.
///
/// A directory that only wraps a single subdirectory (as archives often do)
/// is looked through.
///
/// # Errors
///
/// * [`TtsError::Io`] if the directory cannot be read
/// * [`TtsError::InvalidVoice`] if the layout is not recognized
pub fn inspect_voice_dir(dir: &Path) -> Result<VoiceManifest, TtsError> {
    // sherpa-onnx expects absolute paths (espeak-ng data in particular).
    let dir = std::path::absolute(dir)?;
    let listing = Listing::read(&dir)?;
    if !listing.has_file("tokens.txt") && listing.files.is_empty() && listing.dirs.len() == 1 {
        return inspect_voice_dir(&dir.join(&listing.dirs[0]));
    }
    if !listing.has_file("tokens.txt") {
        return Err(TtsError::invalid(format!(
            "{} has no tokens.txt",
            dir.display()
        )));
    }
    let onnx: Vec<&String> = listing
        .files
        .iter()
        .filter(|f| has_extension(f, "onnx"))
        .collect();
    if onnx.is_empty() {
        return Err(TtsError::invalid(format!(
            "{} has no .onnx model",
            dir.display()
        )));
    }

    let mut manifest = VoiceManifest {
        name: dir
            .file_name()
            .map_or_else(|| "voice".to_owned(), |n| n.to_string_lossy().into_owned()),
        kind: VoiceKind::Vits,
        model: dir.join(pick_model(&onnx)),
        tokens: dir.join("tokens.txt"),
        data_dir: listing
            .dirs
            .iter()
            .any(|d| d == "espeak-ng-data")
            .then(|| dir.join("espeak-ng-data")),
        voices: None,
        lexicon: listing
            .has_file("lexicon.txt")
            .then(|| dir.join("lexicon.txt")),
        vocoder: None,
        speakers: 1,
        sample_rate: None,
        dir,
    };
    if listing.has_file("voices.bin") {
        fill_kokoro(&mut manifest, &listing);
    } else if let Some(vocoder) = onnx.iter().find(|f| is_vocoder(f)) {
        fill_matcha(&mut manifest, &onnx, vocoder)?;
    } else if manifest.name.starts_with("matcha") {
        return Err(TtsError::invalid(format!(
            "{} looks like a Matcha voice but has no vocoder; add one (e.g. \
             vocos-22khz-univ.onnx from sherpa-onnx's vocoder-models release)",
            manifest.dir.display()
        )));
    } else {
        fill_vits(&mut manifest);
    }
    log::debug!(
        "tts.inspect kind={} model={}",
        manifest.kind,
        manifest.model.display()
    );
    Ok(manifest)
}

fn fill_kokoro(manifest: &mut VoiceManifest, listing: &Listing) {
    let voices = manifest.dir.join("voices.bin");
    manifest.kind = VoiceKind::Kokoro;
    manifest.speakers = fs::metadata(&voices)
        .ok()
        .map(|m| m.len())
        .filter(|len| *len > 0 && len % KOKORO_SPEAKER_BYTES == 0)
        .and_then(|len| u32::try_from(len / KOKORO_SPEAKER_BYTES).ok())
        .unwrap_or(1);
    manifest.voices = Some(voices);
    manifest.lexicon = kokoro_lexicon(listing).map(|l| manifest.dir.join(l));
    manifest.sample_rate = Some(24_000);
}

fn fill_matcha(
    manifest: &mut VoiceManifest,
    onnx: &[&String],
    vocoder: &str,
) -> Result<(), TtsError> {
    let acoustic: Vec<&String> = onnx.iter().copied().filter(|f| !is_vocoder(f)).collect();
    if acoustic.is_empty() {
        return Err(TtsError::invalid(format!(
            "{} has a vocoder but no acoustic model",
            manifest.dir.display()
        )));
    }
    manifest.kind = VoiceKind::Matcha;
    manifest.model = manifest.dir.join(pick_model(&acoustic));
    manifest.vocoder = Some(manifest.dir.join(vocoder));
    Ok(())
}

/// Reads speaker count and sample rate from a Piper `<model>.onnx.json`.
fn fill_vits(manifest: &mut VoiceManifest) {
    let mut config_path = manifest.model.clone().into_os_string();
    config_path.push(".json");
    let config = fs::read_to_string(config_path).ok();
    let number = |key| {
        config
            .as_deref()
            .and_then(|c| json_number(c, key))
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
    };
    manifest.speakers = number("num_speakers").unwrap_or(1);
    manifest.sample_rate = number("sample_rate");
    if manifest.data_dir.is_none() && manifest.lexicon.is_none() {
        log::debug!(
            "tts.inspect no_phonemizer dir={} (character-based voice?)",
            manifest.dir.display()
        );
    }
}

struct Listing {
    files: Vec<String>,
    dirs: Vec<String>,
}

impl Listing {
    fn read(dir: &Path) -> Result<Self, TtsError> {
        let mut files = Vec::new();
        let mut dirs = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                dirs.push(name);
            } else if file_type.is_file() {
                files.push(name);
            }
        }
        files.sort();
        dirs.sort();
        Ok(Self { files, dirs })
    }

    fn has_file(&self, name: &str) -> bool {
        self.files.iter().any(|f| f == name)
    }
}

fn has_extension(name: &str, ext: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn is_vocoder(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    ["vocos", "hifigan", "vocoder"]
        .iter()
        .any(|needle| lower.contains(needle))
}

/// Prefers `model.onnx`, then full-precision over `.int8.onnx`, then the
/// first name in sorted order.
fn pick_model<'a>(candidates: &[&'a String]) -> &'a str {
    candidates
        .iter()
        .min_by_key(|name| {
            let rank = if name.as_str() == "model.onnx" {
                0
            } else if name.contains(".int8.") {
                2
            } else {
                1
            };
            (rank, name.as_str())
        })
        .map(|name| name.as_str())
        .expect("candidates is not empty")
}

/// Kokoro multi-lingual packs ship per-language lexicons; this app reads
/// English books, so prefer the US English one.
fn kokoro_lexicon(listing: &Listing) -> Option<&str> {
    let lexicons: Vec<&String> = listing
        .files
        .iter()
        .filter(|f| f.starts_with("lexicon") && has_extension(f, "txt"))
        .collect();
    ["lexicon-us-en.txt", "lexicon-gb-en.txt", "lexicon.txt"]
        .iter()
        .find(|preferred| lexicons.iter().any(|l| l == *preferred))
        .copied()
        .or_else(|| lexicons.first().map(|l| l.as_str()))
}

/// Finds the first `"key": <integer>` in a JSON document. Good enough for
/// Piper's flat `num_speakers` / `sample_rate` fields without a JSON parser.
fn json_number(json: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"");
    let rest = &json[json.find(&needle)? + needle.len()..];
    let rest = rest.trim_start().strip_prefix(':')?.trim_start();
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(dir: &Path, names: &[&str]) {
        for name in names {
            let path = dir.join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            if name.ends_with('/') {
                fs::create_dir_all(&path).unwrap();
            } else {
                fs::write(&path, b"").unwrap();
            }
        }
    }

    #[test]
    fn recognizes_piper_vits() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("vits-piper-en_US-amy-low");
        touch(
            &dir,
            &[
                "en_US-amy-low.onnx",
                "tokens.txt",
                "MODEL_CARD",
                "espeak-ng-data/phontab",
            ],
        );
        fs::write(
            dir.join("en_US-amy-low.onnx.json"),
            r#"{"audio": {"sample_rate": 16000, "quality": "low"}, "num_speakers": 1}"#,
        )
        .unwrap();
        let m = inspect_voice_dir(&dir).unwrap();
        assert_eq!(m.kind, VoiceKind::Vits);
        assert_eq!(m.name, "vits-piper-en_US-amy-low");
        assert_eq!(m.model, dir.join("en_US-amy-low.onnx"));
        assert_eq!(m.tokens, dir.join("tokens.txt"));
        assert_eq!(m.data_dir, Some(dir.join("espeak-ng-data")));
        assert_eq!(m.lexicon, None);
        assert_eq!(m.voices, None);
        assert_eq!(m.speakers, 1);
        assert_eq!(m.sample_rate, Some(16_000));
    }

    #[test]
    fn recognizes_multi_speaker_piper_and_prefers_fp32() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("vits-piper-en_US-libritts_r-medium");
        touch(
            &dir,
            &[
                "en_US-libritts_r-medium.int8.onnx",
                "en_US-libritts_r-medium.onnx",
                "tokens.txt",
                "espeak-ng-data/",
            ],
        );
        fs::write(
            dir.join("en_US-libritts_r-medium.onnx.json"),
            r#"{"audio":{"sample_rate":22050},"num_speakers":904}"#,
        )
        .unwrap();
        let m = inspect_voice_dir(&dir).unwrap();
        assert_eq!(m.model, dir.join("en_US-libritts_r-medium.onnx"));
        assert_eq!(m.speakers, 904);
        assert_eq!(m.sample_rate, Some(22_050));
    }

    #[test]
    fn recognizes_lexicon_vits() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("vits-ljs");
        touch(&dir, &["vits-ljs.onnx", "lexicon.txt", "tokens.txt"]);
        let m = inspect_voice_dir(&dir).unwrap();
        assert_eq!(m.kind, VoiceKind::Vits);
        assert_eq!(m.lexicon, Some(dir.join("lexicon.txt")));
        assert_eq!(m.data_dir, None);
        assert_eq!(m.sample_rate, None);
    }

    #[test]
    fn recognizes_kokoro() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("kokoro-multi-lang-v1_0");
        touch(
            &dir,
            &[
                "model.onnx",
                "tokens.txt",
                "lexicon-zh.txt",
                "lexicon-us-en.txt",
                "espeak-ng-data/",
                "dict/jieba.dict.utf8",
            ],
        );
        fs::write(
            dir.join("voices.bin"),
            vec![0_u8; usize::try_from(KOKORO_SPEAKER_BYTES * 3).unwrap()],
        )
        .unwrap();
        let m = inspect_voice_dir(&dir).unwrap();
        assert_eq!(m.kind, VoiceKind::Kokoro);
        assert_eq!(m.model, dir.join("model.onnx"));
        assert_eq!(m.voices, Some(dir.join("voices.bin")));
        assert_eq!(m.lexicon, Some(dir.join("lexicon-us-en.txt")));
        assert_eq!(m.data_dir, Some(dir.join("espeak-ng-data")));
        assert_eq!(m.speakers, 3);
        assert_eq!(m.sample_rate, Some(24_000));
    }

    #[test]
    fn recognizes_matcha() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("matcha-icefall-en_US-ljspeech");
        touch(
            &dir,
            &[
                "model-steps-3.onnx",
                "vocos-22khz-univ.onnx",
                "tokens.txt",
                "espeak-ng-data/",
            ],
        );
        let m = inspect_voice_dir(&dir).unwrap();
        assert_eq!(m.kind, VoiceKind::Matcha);
        assert_eq!(m.model, dir.join("model-steps-3.onnx"));
        assert_eq!(m.vocoder, Some(dir.join("vocos-22khz-univ.onnx")));
        assert_eq!(m.data_dir, Some(dir.join("espeak-ng-data")));
    }

    #[test]
    fn matcha_without_vocoder_is_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("matcha-icefall-en_US-ljspeech");
        touch(
            &dir,
            &["model-steps-3.onnx", "tokens.txt", "espeak-ng-data/"],
        );
        let err = inspect_voice_dir(&dir).unwrap_err();
        assert!(matches!(err, TtsError::InvalidVoice { .. }), "{err}");
    }

    #[test]
    fn looks_through_single_wrapper_dir() {
        let tmp = tempfile::tempdir().unwrap();
        touch(
            tmp.path(),
            &[
                "inner/voice.onnx",
                "inner/tokens.txt",
                "inner/espeak-ng-data/",
            ],
        );
        let m = inspect_voice_dir(tmp.path()).unwrap();
        assert_eq!(m.name, "inner");
        assert_eq!(m.model, tmp.path().join("inner/voice.onnx"));
    }

    #[test]
    fn rejects_incomplete_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(matches!(
            inspect_voice_dir(tmp.path()),
            Err(TtsError::InvalidVoice { .. })
        ));
        touch(tmp.path(), &["tokens.txt"]);
        assert!(matches!(
            inspect_voice_dir(tmp.path()),
            Err(TtsError::InvalidVoice { .. })
        ));
        assert!(matches!(
            inspect_voice_dir(&tmp.path().join("missing")),
            Err(TtsError::Io(_))
        ));
    }

    #[test]
    fn json_number_reads_flat_fields() {
        assert_eq!(
            json_number(r#"{"a": {"sample_rate" : 22050}}"#, "sample_rate"),
            Some(22_050)
        );
        assert_eq!(
            json_number(r#"{"num_speakers": "x"}"#, "num_speakers"),
            None
        );
        assert_eq!(json_number("{}", "num_speakers"), None);
    }
}
