//! sherpa-onnx C API bindings (offline TTS subset) and the [`SpeechEngine`]
//! built on them.
//!
//! The structs mirror `sherpa-onnx/c-api/c-api.h` of the release pinned in
//! `build.rs` (v1.13.8) field for field; they are passed by pointer, so
//! their layout must match exactly. Re-check them when bumping the version.

use std::ffi::{CString, c_char};
use std::path::Path;
use std::ptr;

use crate::voice::VoiceManifest;
use crate::{SpeechEngine, TtsError, VoiceKind};

#[allow(clippy::struct_field_names)] // Field names mirror the C header.
mod ffi {
    use std::ffi::c_char;

    #[repr(C)]
    pub struct VitsModelConfig {
        pub model: *const c_char,
        pub lexicon: *const c_char,
        pub tokens: *const c_char,
        pub data_dir: *const c_char,
        pub noise_scale: f32,
        pub noise_scale_w: f32,
        pub length_scale: f32,
        pub dict_dir: *const c_char,
    }

    #[repr(C)]
    pub struct MatchaModelConfig {
        pub acoustic_model: *const c_char,
        pub vocoder: *const c_char,
        pub lexicon: *const c_char,
        pub tokens: *const c_char,
        pub data_dir: *const c_char,
        pub noise_scale: f32,
        pub length_scale: f32,
        pub dict_dir: *const c_char,
    }

    #[repr(C)]
    pub struct KokoroModelConfig {
        pub model: *const c_char,
        pub voices: *const c_char,
        pub tokens: *const c_char,
        pub data_dir: *const c_char,
        pub length_scale: f32,
        pub dict_dir: *const c_char,
        pub lexicon: *const c_char,
        pub lang: *const c_char,
    }

    #[repr(C)]
    pub struct KittenModelConfig {
        pub model: *const c_char,
        pub voices: *const c_char,
        pub tokens: *const c_char,
        pub data_dir: *const c_char,
        pub length_scale: f32,
    }

    #[repr(C)]
    pub struct ZipvoiceModelConfig {
        pub tokens: *const c_char,
        pub encoder: *const c_char,
        pub decoder: *const c_char,
        pub vocoder: *const c_char,
        pub data_dir: *const c_char,
        pub lexicon: *const c_char,
        pub feat_scale: f32,
        pub t_shift: f32,
        pub target_rms: f32,
        pub guidance_scale: f32,
    }

    #[repr(C)]
    pub struct PocketModelConfig {
        pub lm_flow: *const c_char,
        pub lm_main: *const c_char,
        pub encoder: *const c_char,
        pub decoder: *const c_char,
        pub text_conditioner: *const c_char,
        pub vocab_json: *const c_char,
        pub token_scores_json: *const c_char,
        pub voice_embedding_cache_capacity: i32,
    }

    #[repr(C)]
    pub struct SupertonicModelConfig {
        pub duration_predictor: *const c_char,
        pub text_encoder: *const c_char,
        pub vector_estimator: *const c_char,
        pub vocoder: *const c_char,
        pub tts_json: *const c_char,
        pub unicode_indexer: *const c_char,
        pub voice_style: *const c_char,
    }

    #[repr(C)]
    pub struct ModelConfig {
        pub vits: VitsModelConfig,
        pub num_threads: i32,
        pub debug: i32,
        pub provider: *const c_char,
        pub matcha: MatchaModelConfig,
        pub kokoro: KokoroModelConfig,
        pub kitten: KittenModelConfig,
        pub zipvoice: ZipvoiceModelConfig,
        pub pocket: PocketModelConfig,
        pub supertonic: SupertonicModelConfig,
    }

    #[repr(C)]
    pub struct TtsConfig {
        pub model: ModelConfig,
        pub rule_fsts: *const c_char,
        pub max_num_sentences: i32,
        pub rule_fars: *const c_char,
        pub silence_scale: f32,
    }

    #[repr(C)]
    pub struct GeneratedAudio {
        pub samples: *const f32,
        pub n: i32,
        pub sample_rate: i32,
    }

    /// Opaque `SherpaOnnxOfflineTts`.
    #[repr(C)]
    pub struct OfflineTts {
        _private: [u8; 0],
    }

    #[link(name = "sherpa-onnx-c-api")]
    unsafe extern "C" {
        #[link_name = "SherpaOnnxCreateOfflineTts"]
        pub fn create_offline_tts(config: *const TtsConfig) -> *const OfflineTts;
        #[link_name = "SherpaOnnxDestroyOfflineTts"]
        pub fn destroy_offline_tts(tts: *const OfflineTts);
        #[link_name = "SherpaOnnxOfflineTtsSampleRate"]
        pub fn offline_tts_sample_rate(tts: *const OfflineTts) -> i32;
        #[link_name = "SherpaOnnxOfflineTtsNumSpeakers"]
        pub fn offline_tts_num_speakers(tts: *const OfflineTts) -> i32;
        #[link_name = "SherpaOnnxOfflineTtsGenerate"]
        pub fn offline_tts_generate(
            tts: *const OfflineTts,
            text: *const c_char,
            sid: i32,
            speed: f32,
        ) -> *const GeneratedAudio;
        #[link_name = "SherpaOnnxDestroyOfflineTtsGeneratedAudio"]
        pub fn destroy_generated_audio(audio: *const GeneratedAudio);
    }
}

/// Owns the C strings referenced by a config while it is in use.
#[derive(Default)]
struct Strings(Vec<CString>);

impl Strings {
    fn text(&mut self, value: &str) -> Result<*const c_char, TtsError> {
        let value = CString::new(value)
            .map_err(|_| TtsError::invalid("configuration string contains NUL"))?;
        // The heap buffer does not move when the CString is moved into the Vec.
        let pointer = value.as_ptr();
        self.0.push(value);
        Ok(pointer)
    }

    fn path(&mut self, path: &Path) -> Result<*const c_char, TtsError> {
        let text = path
            .to_str()
            .ok_or_else(|| TtsError::invalid(format!("non-UTF-8 path {}", path.display())))?;
        self.text(text)
    }

    fn opt_path(&mut self, path: Option<&Path>) -> Result<*const c_char, TtsError> {
        path.map_or(Ok(ptr::null()), |p| self.path(p))
    }

    /// Comma-joined list (sherpa-onnx's convention for rule files), or NULL.
    fn list(&mut self, paths: &[std::path::PathBuf]) -> Result<*const c_char, TtsError> {
        if paths.is_empty() {
            return Ok(ptr::null());
        }
        let mut joined = Vec::with_capacity(paths.len());
        for path in paths {
            joined.push(
                path.to_str().ok_or_else(|| {
                    TtsError::invalid(format!("non-UTF-8 path {}", path.display()))
                })?,
            );
        }
        self.text(&joined.join(","))
    }
}

fn require_file(path: &Path, what: &str) -> Result<(), TtsError> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() && meta.len() > 0 => Ok(()),
        Ok(_) => Err(TtsError::invalid(format!(
            "{what} {} is empty or not a file",
            path.display()
        ))),
        Err(error) => Err(TtsError::invalid(format!(
            "{what} {} is not readable: {error}",
            path.display()
        ))),
    }
}

/// Text-normalization rule files shipped with some voices (`*.fst`, `*.far`).
fn rule_files(dir: &Path, ext: &str) -> Vec<std::path::PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == ext))
        .collect();
    files.sort();
    files
}

fn default_threads() -> i32 {
    std::thread::available_parallelism()
        .map_or(2, std::num::NonZero::get)
        .min(4)
        .try_into()
        .unwrap_or(2)
}

/// Builds the sherpa-onnx config; the returned pointers borrow `strings`.
fn build_config(
    manifest: &VoiceManifest,
    threads: u32,
    strings: &mut Strings,
) -> Result<ffi::TtsConfig, TtsError> {
    // SAFETY: every field is a pointer, float or integer, for which all-zero
    // (NULL / 0) is valid and means "unset" to sherpa-onnx.
    let mut config: ffi::TtsConfig = unsafe { std::mem::zeroed() };
    let num_threads = if threads == 0 {
        default_threads()
    } else {
        i32::try_from(threads.min(64)).unwrap_or(4)
    };
    config.model.num_threads = num_threads;
    config.model.debug = i32::from(log::log_enabled!(log::Level::Trace));
    config.model.provider = strings.text("cpu")?;
    config.max_num_sentences = 1;
    config.silence_scale = 0.2;
    config.rule_fsts = strings.list(&rule_files(&manifest.dir, "fst"))?;
    config.rule_fars = strings.list(&rule_files(&manifest.dir, "far"))?;

    let tokens = strings.path(&manifest.tokens)?;
    let data_dir = strings.opt_path(manifest.data_dir.as_deref())?;
    let lexicon = strings.opt_path(manifest.lexicon.as_deref())?;
    let model = strings.path(&manifest.model)?;
    match manifest.kind {
        VoiceKind::Vits => {
            config.model.vits = ffi::VitsModelConfig {
                model,
                lexicon,
                tokens,
                data_dir,
                noise_scale: 0.667,
                noise_scale_w: 0.8,
                length_scale: 1.0,
                dict_dir: ptr::null(),
            };
        }
        VoiceKind::Kokoro => {
            let voices = manifest
                .voices
                .as_deref()
                .ok_or_else(|| TtsError::invalid("kokoro voice without voices.bin"))?;
            require_file(voices, "voices")?;
            config.model.kokoro = ffi::KokoroModelConfig {
                model,
                voices: strings.path(voices)?,
                tokens,
                data_dir,
                length_scale: 1.0,
                dict_dir: ptr::null(),
                lexicon,
                lang: ptr::null(),
            };
        }
        VoiceKind::Matcha => {
            let vocoder = manifest
                .vocoder
                .as_deref()
                .ok_or_else(|| TtsError::invalid("matcha voice without a vocoder"))?;
            require_file(vocoder, "vocoder")?;
            config.model.matcha = ffi::MatchaModelConfig {
                acoustic_model: model,
                vocoder: strings.path(vocoder)?,
                lexicon,
                tokens,
                data_dir,
                noise_scale: 0.667,
                length_scale: 1.0,
                dict_dir: ptr::null(),
            };
        }
    }

    Ok(config)
}

pub fn load(manifest: &VoiceManifest, threads: u32) -> Result<Box<dyn SpeechEngine>, TtsError> {
    // sherpa-onnx aborts the process on some load failures (C++ exceptions
    // cannot cross the C API), so check what can be checked up front.
    require_file(&manifest.model, "model")?;
    require_file(&manifest.tokens, "tokens")?;
    if let Some(data_dir) = &manifest.data_dir
        && !data_dir.is_dir()
    {
        return Err(TtsError::invalid(format!(
            "espeak-ng data {} is not a directory",
            data_dir.display()
        )));
    }
    if let Some(lexicon) = &manifest.lexicon {
        require_file(lexicon, "lexicon")?;
    }

    let mut strings = Strings::default();
    let config = build_config(manifest, threads, &mut strings)?;
    let num_threads = config.model.num_threads;
    let started = std::time::Instant::now();
    // SAFETY: `config` and every string it points to (owned by `strings`)
    // outlive the call; sherpa-onnx copies what it keeps.
    let tts = unsafe { ffi::create_offline_tts(&raw const config) };
    drop(strings);
    if tts.is_null() {
        return Err(TtsError::Engine(format!(
            "sherpa-onnx rejected voice {} (see logcat/stderr)",
            manifest.name
        )));
    }
    let engine = SherpaEngine { tts };
    // SAFETY: `tts` is a valid handle owned by `engine`.
    let (sample_rate, speakers) = unsafe {
        (
            ffi::offline_tts_sample_rate(engine.tts),
            ffi::offline_tts_num_speakers(engine.tts),
        )
    };
    let sample_rate = u32::try_from(sample_rate)
        .ok()
        .filter(|rate| *rate > 0)
        .ok_or_else(|| TtsError::Engine(format!("invalid sample rate {sample_rate}")))?;
    log::info!(
        "tts.load name={} kind={} sample_rate={sample_rate} speakers={speakers} threads={num_threads} ms={}",
        manifest.name,
        manifest.kind,
        started.elapsed().as_millis()
    );
    Ok(Box::new(LoadedEngine {
        engine,
        sample_rate,
        speakers: u32::try_from(speakers).unwrap_or(0),
    }))
}

/// Owns a `SherpaOnnxOfflineTts` handle.
struct SherpaEngine {
    tts: *const ffi::OfflineTts,
}

// SAFETY: the handle is not tied to the creating thread; `SpeechEngine`
// requires `&mut self` for generation, so it is never used concurrently.
unsafe impl Send for SherpaEngine {}

impl Drop for SherpaEngine {
    fn drop(&mut self) {
        // SAFETY: `tts` came from `create_offline_tts` and is destroyed once.
        unsafe { ffi::destroy_offline_tts(self.tts) };
    }
}

struct LoadedEngine {
    engine: SherpaEngine,
    sample_rate: u32,
    /// Speaker count reported by the model (0 if unknown).
    speakers: u32,
}

impl SpeechEngine for LoadedEngine {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn synthesize(&mut self, text: &str, speed: f32, speaker: u32) -> Result<Vec<f32>, TtsError> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if speaker > 0 && speaker >= self.speakers.max(1) {
            return Err(TtsError::InvalidSpeaker {
                speaker,
                speakers: self.speakers.max(1),
            });
        }
        let speed = if speed.is_finite() {
            speed.clamp(0.5, 2.0)
        } else {
            1.0
        };
        // Interior NULs (e.g. from OCR garbage) cannot cross the C API.
        let text = CString::new(text.replace('\0', " "))
            .map_err(|_| TtsError::Engine("text contains NUL".to_owned()))?;
        let sid = i32::try_from(speaker).map_err(|_| TtsError::InvalidSpeaker {
            speaker,
            speakers: self.speakers,
        })?;
        // SAFETY: valid handle and NUL-terminated text that outlives the call.
        let audio =
            unsafe { ffi::offline_tts_generate(self.engine.tts, text.as_ptr(), sid, speed) };
        if audio.is_null() {
            return Err(TtsError::Engine("sherpa-onnx produced no audio".to_owned()));
        }
        // SAFETY: non-null result of a successful generate; `samples` holds
        // `n` floats until the audio is destroyed below.
        let samples = unsafe {
            let audio_ref = &*audio;
            let samples = match usize::try_from(audio_ref.n) {
                Ok(n) if n > 0 && !audio_ref.samples.is_null() => {
                    std::slice::from_raw_parts(audio_ref.samples, n).to_vec()
                }
                _ => Vec::new(),
            };
            ffi::destroy_generated_audio(audio);
            samples
        };
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::ffi;

    /// Sizes and offsets of the C structs for LP64 targets (`x86_64`/`aarch64`
    /// Linux and Android), computed from the v1.13.8 header with clang.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn struct_layout_matches_c_header() {
        assert_eq!(size_of::<ffi::VitsModelConfig>(), 56);
        assert_eq!(size_of::<ffi::MatchaModelConfig>(), 56);
        assert_eq!(size_of::<ffi::KokoroModelConfig>(), 64);
        assert_eq!(size_of::<ffi::KittenModelConfig>(), 40);
        assert_eq!(size_of::<ffi::ZipvoiceModelConfig>(), 64);
        assert_eq!(size_of::<ffi::PocketModelConfig>(), 64);
        assert_eq!(size_of::<ffi::SupertonicModelConfig>(), 56);
        assert_eq!(size_of::<ffi::ModelConfig>(), 416);
        assert_eq!(offset_of!(ffi::ModelConfig, matcha), 72);
        assert_eq!(offset_of!(ffi::ModelConfig, supertonic), 360);
        assert_eq!(size_of::<ffi::TtsConfig>(), 448);
        assert_eq!(offset_of!(ffi::TtsConfig, rule_fars), 432);
        assert_eq!(offset_of!(ffi::TtsConfig, silence_scale), 440);
        assert_eq!(size_of::<ffi::GeneratedAudio>(), 16);
    }
}
