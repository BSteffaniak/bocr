#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! UniFFI bindings for the bocr mobile apps.
//!
//! Kotlin sees `BocrApi` (library, review, reader, export, voices),
//! `ScanSession` (live camera pipeline) and `NeuralVoice` (PCM synthesis).
//! Every method is blocking: call from a background dispatcher, except
//! `ScanSession::analyze_frame`, which is bounded and meant for the camera
//! analyzer thread.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bocr_mobile_core::{App, AppConfig, CoreError};
use bocr_ordering_models::OverrideKind;
use bocr_text_models::TextAnchor;

uniffi::setup_scaffolding!();

mod convert;
mod types;

pub use types::*;

impl From<CoreError> for BocrFfiError {
    fn from(error: CoreError) -> Self {
        let detail = error.to_string();
        match error {
            CoreError::Library(bocr_library::LibraryError::NotFound { .. })
            | CoreError::NotFound(_) => Self::NotFound { detail },
            CoreError::Library(_) | CoreError::Io(_) => Self::Storage { detail },
            CoreError::Vision(_) | CoreError::Ocr(_) => Self::Recognition { detail },
            CoreError::Export(_) => Self::Export { detail },
            CoreError::Tts(_) => Self::Speech { detail },
            CoreError::InvalidArgument(_) => Self::InvalidArgument { detail },
            CoreError::Session(_) => Self::Internal { detail },
        }
    }
}

fn label(text: &str) -> Result<bocr_ocr_models::PageLabel, BocrFfiError> {
    bocr_mobile_core::overview::parse_label(text)
        .map_err(|detail| BocrFfiError::InvalidArgument { detail })
}

/// Library, review, reader, export and voice management.
#[derive(uniffi::Object)]
pub struct BocrApi {
    app: App,
}

// UniFFI exported methods receive owned arguments from the foreign side.
#[allow(clippy::needless_pass_by_value)]
#[uniffi::export]
impl BocrApi {
    /// Opens (creating if needed) the library in `storage_dir`.
    ///
    /// `tessdata_dir` holds `<fast_language>.traineddata` and
    /// `<best_language>.traineddata` (e.g. `eng_fast`, `eng`).
    ///
    /// # Errors
    ///
    /// * the library database cannot be opened or migrated
    #[uniffi::constructor]
    pub fn new(
        storage_dir: String,
        tessdata_dir: Option<String>,
        fast_language: String,
        best_language: String,
    ) -> Result<Arc<Self>, BocrFfiError> {
        let app = App::open(AppConfig {
            storage_dir: PathBuf::from(storage_dir),
            tessdata_dir: tessdata_dir.map(PathBuf::from),
            fast_language,
            best_language,
            ocr_workers: None,
        })?;
        Ok(Arc::new(Self { app }))
    }

    /// Books, most recently updated first.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn list_books(&self) -> Result<Vec<BookSummaryFfi>, BocrFfiError> {
        Ok(self
            .app
            .list_books()?
            .into_iter()
            .map(convert::listing)
            .collect())
    }

    /// Creates a book.
    ///
    /// # Errors
    ///
    /// * storage fails or the title is empty
    pub fn create_book(
        &self,
        title: String,
        author: Option<String>,
    ) -> Result<BookFfi, BocrFfiError> {
        Ok(convert::book(
            self.app.create_book(&title, author.as_deref())?,
        ))
    }

    /// Renames a book / changes its author.
    ///
    /// # Errors
    ///
    /// * the book does not exist or storage fails
    pub fn update_book(
        &self,
        book_id: i64,
        title: String,
        author: Option<String>,
    ) -> Result<BookFfi, BocrFfiError> {
        Ok(convert::book(self.app.update_book(
            book_id,
            &title,
            author.as_deref(),
        )?))
    }

    /// Deletes a book with all its captures and images.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn delete_book(&self, book_id: i64) -> Result<(), BocrFfiError> {
        Ok(self.app.delete_book(book_id)?)
    }

    /// Enables scan diagnostics for sessions started from now on: every
    /// session writes frame metrics, stills and OCR results under `dir`
    /// (`None` disables).
    pub fn set_diagnostics_dir(&self, dir: Option<String>) {
        self.app.set_diagnostics_dir(dir.map(PathBuf::from));
    }

    /// Starts (or resumes) scanning a book.
    ///
    /// # Errors
    ///
    /// * the book does not exist, storage fails or OCR cannot start
    pub fn start_scan(&self, book_id: i64) -> Result<Arc<ScanSession>, BocrFfiError> {
        Ok(Arc::new(ScanSession {
            session: self.app.start_scan(book_id)?,
        }))
    }

    /// Pages in order, gaps, fix list and coverage.
    ///
    /// # Errors
    ///
    /// * the book does not exist or storage fails
    pub fn book_overview(&self, book_id: i64) -> Result<BookOverviewFfi, BocrFfiError> {
        let book = self.app.book(book_id)?;
        let derived = self.app.derived(book_id)?;
        Ok(convert::overview(book, &derived))
    }

    /// Details of one page (any observation id of the page works as `page_key`).
    ///
    /// # Errors
    ///
    /// * the page does not exist or storage fails
    pub fn page_detail(&self, book_id: i64, page_key: i64) -> Result<PageDetailFfi, BocrFfiError> {
        let derived = self.app.derived(book_id)?;
        let detail = self.app.page_detail(book_id, page_key)?;
        Ok(convert::page_detail(detail, &derived))
    }

    /// Moves a page right after another (`after_page_key = None`: first).
    ///
    /// # Errors
    ///
    /// * a page does not exist or storage fails
    pub fn move_page(
        &self,
        book_id: i64,
        page_key: i64,
        after_page_key: Option<i64>,
    ) -> Result<(), BocrFfiError> {
        self.app.apply_override(
            book_id,
            OverrideKind::PlaceAfter {
                target: page_key,
                anchor: after_page_key,
            },
        )?;
        Ok(())
    }

    /// Sets a page's number (`"57"` or `"xiv"`).
    ///
    /// # Errors
    ///
    /// * the label cannot be parsed, the page does not exist or storage fails
    pub fn set_page_label(
        &self,
        book_id: i64,
        page_key: i64,
        label: String,
    ) -> Result<(), BocrFfiError> {
        let label = self::label(&label)?;
        self.app.apply_override(
            book_id,
            OverrideKind::SetLabel {
                target: page_key,
                label,
            },
        )?;
        Ok(())
    }

    /// Removes a page from the book (junk capture).
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn exclude_page(&self, book_id: i64, page_key: i64) -> Result<(), BocrFfiError> {
        self.app
            .apply_override(book_id, OverrideKind::Exclude { target: page_key })?;
        Ok(())
    }

    /// Splits one shot off into its own page (it was a different page).
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn detach_shot(&self, book_id: i64, observation_id: i64) -> Result<(), BocrFfiError> {
        self.app.apply_override(
            book_id,
            OverrideKind::Detach {
                target: observation_id,
            },
        )?;
        Ok(())
    }

    /// Declares two pages to be the same physical page.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn merge_pages(
        &self,
        book_id: i64,
        page_key: i64,
        other_page_key: i64,
    ) -> Result<(), BocrFfiError> {
        self.app.apply_override(
            book_id,
            OverrideKind::Merge {
                target: page_key,
                other: other_page_key,
            },
        )?;
        Ok(())
    }

    /// Uses this shot as its page's image and base text.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn prefer_shot(&self, book_id: i64, observation_id: i64) -> Result<(), BocrFfiError> {
        self.app.apply_override(
            book_id,
            OverrideKind::PreferShot {
                target: observation_id,
            },
        )?;
        Ok(())
    }

    /// Marks a missing page as intentionally absent (blank, illustration).
    ///
    /// # Errors
    ///
    /// * the label cannot be parsed or storage fails
    pub fn acknowledge_missing(&self, book_id: i64, label: String) -> Result<(), BocrFfiError> {
        let label = self::label(&label)?;
        self.app
            .apply_override(book_id, OverrideKind::AcknowledgeMissing { label })?;
        Ok(())
    }

    /// User corrections, newest first.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn overrides(&self, book_id: i64) -> Result<Vec<OverrideFfi>, BocrFfiError> {
        let derived = self.app.derived(book_id)?;
        Ok(self
            .app
            .overrides(book_id)?
            .into_iter()
            .map(|added| convert::override_entry(&added, &derived))
            .collect())
    }

    /// Undoes a user correction.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn remove_override(&self, book_id: i64, override_id: i64) -> Result<(), BocrFfiError> {
        Ok(self.app.remove_override(book_id, override_id)?)
    }

    /// Replaces a page's text.
    ///
    /// # Errors
    ///
    /// * the page does not exist or storage fails
    pub fn edit_page_text(
        &self,
        book_id: i64,
        page_key: i64,
        text: String,
    ) -> Result<(), BocrFfiError> {
        Ok(self.app.edit_page_text(book_id, page_key, &text)?)
    }

    /// The reconstructed book for the reader and TTS.
    ///
    /// # Errors
    ///
    /// * the book does not exist or storage fails
    pub fn book_text(&self, book_id: i64) -> Result<BookTextFfi, BocrFfiError> {
        Ok(convert::book_text(self.app.book_text(book_id)?))
    }

    /// Saved reading/listening position.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn reading_position(&self, book_id: i64) -> Result<Option<AnchorFfi>, BocrFfiError> {
        Ok(self.app.reading_position(book_id)?.map(|anchor| AnchorFfi {
            page: anchor.page,
            offset: anchor.offset,
        }))
    }

    /// Saves the reading/listening position.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn set_reading_position(
        &self,
        book_id: i64,
        anchor: AnchorFfi,
    ) -> Result<(), BocrFfiError> {
        Ok(self.app.set_reading_position(
            book_id,
            TextAnchor {
                page: anchor.page,
                offset: anchor.offset,
            },
        )?)
    }

    /// Writes the book to `out_path` in `format`.
    ///
    /// # Errors
    ///
    /// * the book does not exist, storage or writing fails
    pub fn export_book(
        &self,
        book_id: i64,
        format: ExportFormatFfi,
        out_path: String,
    ) -> Result<(), BocrFfiError> {
        Ok(self.app.export(
            book_id,
            convert::export_format(format),
            Path::new(&out_path),
        )?)
    }

    /// Whether this build includes the neural TTS engine.
    #[must_use]
    pub const fn neural_tts_available(&self) -> bool {
        bocr_tts::neural_tts_available()
    }

    /// Installed neural voices.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn voices(&self) -> Result<Vec<VoiceFfi>, BocrFfiError> {
        Ok(self.app.voices()?.iter().map(convert::voice).collect())
    }

    /// Imports a voice from a local directory or archive (.zip, .tar.bz2, .tar.gz).
    ///
    /// # Errors
    ///
    /// * the voice layout is not recognized, or copying fails
    pub fn import_voice(&self, path: String) -> Result<VoiceFfi, BocrFfiError> {
        Ok(convert::voice(&self.app.import_voice(Path::new(&path))?))
    }

    /// Removes an installed voice and its files.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn remove_voice(&self, voice_id: i64) -> Result<(), BocrFfiError> {
        Ok(self.app.remove_voice(voice_id)?)
    }

    /// Loads a voice for synthesis.
    ///
    /// # Errors
    ///
    /// * the voice does not exist, neural TTS is unavailable, or loading fails
    pub fn load_voice(&self, voice_id: i64) -> Result<Arc<NeuralVoice>, BocrFfiError> {
        Ok(Arc::new(NeuralVoice {
            voice: self.app.load_voice(voice_id)?,
        }))
    }
}

/// A live scanning session for one book.
#[derive(uniffi::Object)]
pub struct ScanSession {
    session: bocr_mobile_core::ScanSession,
}

// UniFFI exported methods receive owned arguments from the foreign side.
#[allow(clippy::needless_pass_by_value)]
#[uniffi::export]
impl ScanSession {
    /// Analyzes a preview frame (luma plane). Bounded time; call on the
    /// camera analyzer thread. When the result has `capture_request`, take a
    /// full-resolution still and pass it to `submit_still*` with that id.
    /// An invalid buffer yields empty feedback.
    #[must_use]
    pub fn analyze_frame(
        &self,
        luma: Vec<u8>,
        width: u32,
        height: u32,
        row_stride: u32,
        rotation_degrees: i32,
        timestamp_ms: u64,
    ) -> FrameFeedbackFfi {
        match self.session.analyze_frame(
            &luma,
            width,
            height,
            row_stride,
            rotation_degrees,
            timestamp_ms,
        ) {
            Ok(feedback) => convert::frame_feedback(feedback),
            Err(error) => {
                log::warn!("ffi.analyze_frame {error}");
                FrameFeedbackFfi {
                    regions: Vec::new(),
                    capture_request: None,
                    pending_ocr: 0,
                    is_spread: false,
                    steady: false,
                    backlogged: false,
                }
            }
        }
    }

    /// Submits a full-resolution still as a luma plane. Returns immediately;
    /// results arrive as events.
    ///
    /// # Errors
    ///
    /// * the buffer does not match the dimensions, or the session is finished
    pub fn submit_still(
        &self,
        trigger_id: u64,
        luma: Vec<u8>,
        width: u32,
        height: u32,
        row_stride: u32,
        rotation_degrees: i32,
    ) -> Result<(), BocrFfiError> {
        Ok(self.session.submit_still(
            trigger_id,
            &luma,
            width,
            height,
            row_stride,
            rotation_degrees,
        )?)
    }

    /// Submits a full-resolution still as JPEG bytes (decoded in Rust).
    ///
    /// # Errors
    ///
    /// * the JPEG cannot be decoded, or the session is finished
    pub fn submit_still_jpeg(
        &self,
        trigger_id: u64,
        jpeg: Vec<u8>,
        rotation_degrees: i32,
    ) -> Result<(), BocrFfiError> {
        Ok(self
            .session
            .submit_still_jpeg(trigger_id, &jpeg, rotation_degrees)?)
    }

    /// Requests a capture with the next analyzed frame regardless of
    /// stability ("grab now" button). The next `analyze_frame` result carries
    /// the `capture_request`. Returns 0 (kept for API stability).
    #[must_use]
    pub fn request_capture(&self) -> u64 {
        self.session.request_capture();
        0
    }

    /// Looks for a specific page (`"57"`), e.g. from the fix list; `None` clears.
    ///
    /// # Errors
    ///
    /// * the label cannot be parsed
    pub fn set_target(&self, label: Option<String>) -> Result<(), BocrFfiError> {
        let label = label.as_deref().map(self::label).transpose()?;
        self.session.set_target(label);
        Ok(())
    }

    /// Waits up to `timeout_ms` for background events and returns them (possibly empty).
    #[must_use]
    pub fn poll_events(&self, timeout_ms: u32) -> Vec<ScanEventFfi> {
        self.session
            .poll_events(Duration::from_millis(u64::from(timeout_ms)))
            .into_iter()
            .map(convert::scan_event)
            .collect()
    }

    /// Current coverage of the book.
    #[must_use]
    pub fn coverage(&self) -> CoverageFfi {
        convert::coverage(self.session.coverage())
    }

    /// Ends the session: pending OCR finishes in the background, no new stills are accepted.
    pub fn finish(&self) {
        self.session.finish();
    }
}

/// A loaded neural voice.
#[derive(uniffi::Object)]
pub struct NeuralVoice {
    voice: bocr_mobile_core::Voice,
}

// UniFFI exported methods receive owned arguments from the foreign side.
#[allow(clippy::needless_pass_by_value)]
#[uniffi::export]
impl NeuralVoice {
    /// Output sample rate (Hz).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.voice.sample_rate()
    }

    /// Synthesizes `text` to mono 16-bit PCM. `speed` 0.5-2.0.
    ///
    /// # Errors
    ///
    /// * synthesis fails
    pub fn synthesize(
        &self,
        text: String,
        speed: f32,
        speaker: u32,
    ) -> Result<Vec<i16>, BocrFfiError> {
        Ok(self.voice.synthesize(&text, speed, speaker)?)
    }
}
