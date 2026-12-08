//! Neural voice management.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use bocr_library_models::VoiceRecord;
use bocr_tts::{SpeechEngine, VoiceManifest};

use crate::app::App;
use crate::error::{CoreError, Result};

fn voices_dir(app: &App) -> PathBuf {
    app.storage_dir().join("voices")
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else if kind.is_file() {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

pub fn import(app: &App, path: &Path) -> Result<VoiceRecord> {
    let root = voices_dir(app);
    std::fs::create_dir_all(&root)?;
    let manifest: VoiceManifest = if path.is_dir() {
        let source = bocr_tts::inspect_voice_dir(path)?;
        let name = sanitize(&source.name);
        let dest = root.join(&name);
        if dest.exists() {
            return Err(CoreError::InvalidArgument(format!(
                "voice '{name}' is already installed"
            )));
        }
        copy_dir(path, &dest)?;
        bocr_tts::inspect_voice_dir(&dest)?
    } else {
        bocr_tts::import_voice_archive(path, &root)?
    };
    let settings = format!("{{\"speakers\":{}}}", manifest.speakers);
    let record = app.shared.block_on(app.shared.library.add_voice(
        &manifest.name,
        manifest.kind.as_str(),
        &manifest.dir.to_string_lossy(),
        &settings,
    ))?;
    Ok(record)
}

fn sanitize(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "voice".to_string()
    } else {
        cleaned
    }
}

fn record(app: &App, voice_id: i64) -> Result<VoiceRecord> {
    app.voices()?
        .into_iter()
        .find(|voice| voice.id == voice_id)
        .ok_or_else(|| CoreError::NotFound(format!("voice {voice_id}")))
}

pub fn remove(app: &App, voice_id: i64) -> Result<()> {
    let voice = record(app, voice_id)?;
    app.shared
        .block_on(app.shared.library.remove_voice(voice_id))?;
    let path = PathBuf::from(&voice.path);
    // Only delete inside our voices directory.
    if path.starts_with(voices_dir(app)) && path.exists() {
        std::fs::remove_dir_all(path)?;
    }
    Ok(())
}

/// Number of speakers recorded for a voice.
#[must_use]
pub fn speakers(voice: &VoiceRecord) -> u32 {
    serde_speakers(&voice.settings_json).unwrap_or(1)
}

fn serde_speakers(json: &str) -> Option<u32> {
    let start = json.find("\"speakers\":")? + "\"speakers\":".len();
    let digits: String = json[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

/// A loaded voice. Synthesis is serialized per voice.
pub struct Voice {
    engine: Mutex<Box<dyn SpeechEngine>>,
    sample_rate: u32,
}

impl std::fmt::Debug for Voice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Voice")
            .field("sample_rate", &self.sample_rate)
            .finish_non_exhaustive()
    }
}

impl Voice {
    /// Output sample rate.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Synthesizes text to 16-bit PCM.
    ///
    /// # Errors
    ///
    /// * synthesis fails
    pub fn synthesize(&self, text: &str, speed: f32, speaker: u32) -> Result<Vec<i16>> {
        let mut pcm = Vec::new();
        for chunk in bocr_tts::chunk_text(text, 400) {
            let samples = self
                .engine
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .synthesize(&chunk, speed.clamp(0.5, 2.0), speaker)?;
            pcm.extend(bocr_tts::to_pcm16(&samples));
        }
        Ok(pcm)
    }
}

pub fn load(app: &App, voice_id: i64) -> Result<Voice> {
    let voice = record(app, voice_id)?;
    let manifest = bocr_tts::inspect_voice_dir(Path::new(&voice.path))?;
    let engine = bocr_tts::load_voice(&manifest, 2)?;
    Ok(Voice {
        sample_rate: engine.sample_rate(),
        engine: Mutex::new(engine),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_speaker_count() {
        assert_eq!(serde_speakers("{\"speakers\":904}"), Some(904));
        assert_eq!(serde_speakers("{}"), None);
    }

    #[test]
    fn sanitizes_names() {
        assert_eq!(sanitize("en_US amy/low"), "en_US_amy_low");
        assert_eq!(sanitize(""), "voice");
    }
}
