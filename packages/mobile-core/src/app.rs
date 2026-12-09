//! The app facade: library, review, reader, export and voices.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use bocr_library::Library;
use bocr_library_models::{Book, BookId, BookSummary, ReadingPosition, VoiceRecord};
use bocr_ocr::{OcrConfig, OcrPool};
use bocr_ordering_models::{ObservationId, OrderOverride, OverrideKind, PageKey, PageSlot};
use bocr_text_models::{BookText, TextAnchor};

use crate::error::{CoreError, Result};
use crate::overview::{self, Derived};
use crate::scan::ScanSession;

/// Where the app keeps its data and how OCR is configured.
#[derive(Clone, Debug)]
pub struct AppConfig {
    /// Library database and page images.
    pub storage_dir: PathBuf,
    /// Directory with `<language>.traineddata`; `None` uses embedded data.
    pub tessdata_dir: Option<PathBuf>,
    /// Language for the fast margin pass (e.g. `eng_fast`).
    pub fast_language: String,
    /// Language for full pages (e.g. `eng`).
    pub best_language: String,
    /// Full-OCR worker count (`None`: automatic).
    pub ocr_workers: Option<usize>,
}

/// Shared state behind [`App`] and its scan sessions (crate-internal).
pub struct Shared {
    pub(crate) runtime: tokio::runtime::Runtime,
    pub(crate) library: Library,
    pub(crate) config: AppConfig,
    ocr: OnceLock<Arc<OcrPool>>,
    ocr_init: Mutex<()>,
    derived: Mutex<BTreeMap<BookId, Arc<Derived>>>,
    diagnostics_dir: Mutex<Option<PathBuf>>,
}

impl Shared {
    /// Where new scan sessions record diagnostics, if enabled.
    pub(crate) fn diagnostics_dir(&self) -> Option<PathBuf> {
        self.diagnostics_dir
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        self.runtime.block_on(future)
    }

    /// Lazily created OCR pool (loading traineddata is slow).
    pub(crate) fn ocr(&self) -> Result<Arc<OcrPool>> {
        if let Some(pool) = self.ocr.get() {
            return Ok(pool.clone());
        }
        let _guard = self.ocr_init.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pool) = self.ocr.get() {
            return Ok(pool.clone());
        }
        let defaults = OcrConfig::default();
        let pool = Arc::new(OcrPool::new(OcrConfig {
            tessdata_dir: self.config.tessdata_dir.clone(),
            fast_language: self.config.fast_language.clone(),
            best_language: self.config.best_language.clone(),
            workers: self.config.ocr_workers.unwrap_or_else(|| {
                // With fast and slow cores, one reader per fast core but one (the
                // still stage runs beside them): more would share the fast cores
                // and make each page slower.
                let fast = bocr_capture::performance_cores().len();
                if fast == 0 {
                    defaults.workers
                } else {
                    fast.saturating_sub(1).clamp(1, defaults.workers)
                }
            }),
        })?);
        let _ = self.ocr.set(pool.clone());
        Ok(pool)
    }

    /// Drops the cached derived state of a book (after any write).
    pub(crate) fn invalidate(&self, book_id: BookId) {
        self.derived
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&book_id);
    }

    /// Solved state of a book (cached until the next write).
    pub(crate) fn derived(&self, book_id: BookId) -> Result<Arc<Derived>> {
        if let Some(derived) = self
            .derived
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&book_id)
        {
            return Ok(derived.clone());
        }
        let snapshot = self.block_on(self.library.snapshot(book_id))?;
        let derived = Arc::new(overview::derive(snapshot));
        self.derived
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(book_id, derived.clone());
        Ok(derived)
    }
}

/// Milliseconds since the Unix epoch.
#[must_use]
pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX)
        })
}

/// Library summary with derived counts.
#[derive(Clone, Debug, PartialEq)]
pub struct BookListing {
    /// Stored summary.
    pub summary: BookSummary,
    /// Physical pages.
    pub page_count: u32,
    /// Unacknowledged missing pages.
    pub missing_count: u32,
    /// Fix-list length.
    pub issue_count: u32,
    /// Reading progress 0-1.
    pub progress: f32,
}

/// One shot of a page.
#[derive(Clone, Debug, PartialEq)]
pub struct Shot {
    /// Observation.
    pub observation_id: ObservationId,
    /// Stored image.
    pub image_path: Option<String>,
    /// Grade.
    pub grade: bocr_ocr_models::QualityGrade,
    /// Score 0-1.
    pub score: f32,
    /// Capture time.
    pub captured_at_ms: i64,
    /// Best shot of its page.
    pub is_best: bool,
}

/// Everything about one page.
#[derive(Clone, Debug, PartialEq)]
pub struct PageDetail {
    /// The page.
    pub page: PageSlot,
    /// Best image.
    pub image_path: Option<String>,
    /// OCR of the best shot (lines with word boxes).
    pub reading: Option<bocr_ocr_models::PageReading>,
    /// Display text (edit or fused).
    pub text: String,
    /// Whether `text` is a user edit.
    pub edited: bool,
    /// Shots, best first.
    pub shots: Vec<Shot>,
}

/// Export formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    /// Plain text.
    PlainText,
    /// Markdown.
    Markdown,
    /// EPUB 3.
    Epub,
    /// Searchable PDF.
    Pdf,
}

/// The app core.
#[derive(Clone)]
pub struct App {
    pub(crate) shared: Arc<Shared>,
}

impl std::fmt::Debug for App {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("App")
            .field("storage_dir", &self.shared.config.storage_dir)
            .finish_non_exhaustive()
    }
}

impl App {
    /// Opens the library.
    ///
    /// # Errors
    ///
    /// * the runtime cannot start or the library cannot be opened
    pub fn open(config: AppConfig) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("bocr-db")
            .enable_all()
            .build()?;
        std::fs::create_dir_all(&config.storage_dir)?;
        let library = runtime.block_on(Library::open(&config.storage_dir))?;
        Ok(Self {
            shared: Arc::new(Shared {
                runtime,
                library,
                config,
                ocr: OnceLock::new(),
                ocr_init: Mutex::new(()),
                derived: Mutex::new(BTreeMap::new()),
                diagnostics_dir: Mutex::new(None),
            }),
        })
    }

    /// Enables (with a directory) or disables scan diagnostics for sessions
    /// started from now on (see [`crate::diagnostics`]).
    pub fn set_diagnostics_dir(&self, dir: Option<PathBuf>) {
        *self
            .shared
            .diagnostics_dir
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = dir;
    }

    fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        self.shared.block_on(future)
    }

    /// Books with derived counts, most recently updated first.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn list_books(&self) -> Result<Vec<BookListing>> {
        let summaries = self.block_on(self.shared.library.list_books())?;
        summaries
            .into_iter()
            .map(|summary| {
                let derived = self.shared.derived(summary.book.id)?;
                let coverage = overview::coverage(&derived.ordered);
                let position =
                    self.block_on(self.shared.library.reading_position(summary.book.id))?;
                let progress = position.map_or(0.0, |position| {
                    let pages: Vec<PageKey> =
                        derived.ordered.pages().map(|page| page.key).collect();
                    let index = derived
                        .ordered
                        .page_of(position.page)
                        .and_then(|page| pages.iter().position(|key| *key == page.key))
                        .unwrap_or(0);
                    #[allow(clippy::cast_precision_loss)] // page counts are small
                    let progress = (index + 1) as f32 / pages.len().max(1) as f32;
                    progress
                });
                Ok(BookListing {
                    summary,
                    page_count: coverage.captured,
                    missing_count: coverage.missing,
                    issue_count: coverage.issues,
                    progress,
                })
            })
            .collect()
    }

    /// Creates a book.
    ///
    /// # Errors
    ///
    /// * the title is empty, or storage fails
    pub fn create_book(&self, title: &str, author: Option<&str>) -> Result<Book> {
        let title = title.trim();
        if title.is_empty() {
            return Err(CoreError::InvalidArgument("title is empty".to_string()));
        }
        let author = author.map(str::trim).filter(|author| !author.is_empty());
        Ok(self.block_on(self.shared.library.create_book(title, author, now_ms()))?)
    }

    /// Updates title/author.
    ///
    /// # Errors
    ///
    /// * the title is empty, the book does not exist, or storage fails
    pub fn update_book(&self, book_id: BookId, title: &str, author: Option<&str>) -> Result<Book> {
        let title = title.trim();
        if title.is_empty() {
            return Err(CoreError::InvalidArgument("title is empty".to_string()));
        }
        let author = author.map(str::trim).filter(|author| !author.is_empty());
        Ok(self.block_on(
            self.shared
                .library
                .update_book(book_id, title, author, now_ms()),
        )?)
    }

    /// Deletes a book and its files.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn delete_book(&self, book_id: BookId) -> Result<()> {
        self.block_on(self.shared.library.delete_book(book_id))?;
        self.shared.invalidate(book_id);
        Ok(())
    }

    /// A book record.
    ///
    /// # Errors
    ///
    /// * the book does not exist or storage fails
    pub fn book(&self, book_id: BookId) -> Result<Book> {
        Ok(self.block_on(self.shared.library.book(book_id))?)
    }

    /// Starts a scan session.
    ///
    /// # Errors
    ///
    /// * the book does not exist, storage fails, or OCR cannot start
    pub fn start_scan(&self, book_id: BookId) -> Result<ScanSession> {
        ScanSession::start(self.shared.clone(), book_id)
    }

    /// Drops a book's cached solved state, after its library data changed
    /// outside this `App` (another process or handle on the same storage).
    pub fn reload(&self, book_id: BookId) {
        self.shared.invalidate(book_id);
    }

    /// Solved state of a book (cached until the next write).
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn derived(&self, book_id: BookId) -> Result<Arc<Derived>> {
        self.shared.derived(book_id)
    }

    fn page(&self, book_id: BookId, key: ObservationId) -> Result<(Arc<Derived>, PageSlot)> {
        let derived = self.shared.derived(book_id)?;
        let page = derived
            .ordered
            .page_of(key)
            .cloned()
            .ok_or_else(|| CoreError::NotFound(format!("page {key}")))?;
        Ok((derived, page))
    }

    /// Details of the page containing `key`.
    ///
    /// # Errors
    ///
    /// * the page does not exist or storage fails
    pub fn page_detail(&self, book_id: BookId, key: ObservationId) -> Result<PageDetail> {
        let (derived, page) = self.page(book_id, key)?;
        let (text, edited) = overview::page_text(&derived, &page);
        let best = derived.observations.get(&page.best);
        let shots = overview::ranked_shots(&derived, &page)
            .into_iter()
            .filter_map(|id| derived.observations.get(&id))
            .map(|observation| {
                let quality = observation.reading.as_ref().map(|reading| &reading.quality);
                Shot {
                    observation_id: observation.id,
                    image_path: observation.image_path.clone(),
                    grade: quality.map_or(bocr_ocr_models::QualityGrade::Poor, |q| q.grade),
                    score: quality.map_or(0.0, |q| q.score),
                    captured_at_ms: observation.captured_at_ms,
                    is_best: observation.id == page.best,
                }
            })
            .collect();
        Ok(PageDetail {
            image_path: overview::page_image(&derived, &page),
            reading: best.and_then(|observation| observation.reading.clone()),
            text,
            edited,
            shots,
            page,
        })
    }

    /// Records a user correction.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn apply_override(&self, book_id: BookId, kind: OverrideKind) -> Result<OrderOverride> {
        let added = self.block_on(self.shared.library.add_override(book_id, kind, now_ms()))?;
        self.shared.invalidate(book_id);
        Ok(added)
    }

    /// User corrections, newest first.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn overrides(&self, book_id: BookId) -> Result<Vec<OrderOverride>> {
        let snapshot = self.block_on(self.shared.library.snapshot(book_id))?;
        let mut overrides = snapshot.overrides;
        overrides.reverse();
        Ok(overrides)
    }

    /// Undoes a correction.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn remove_override(&self, book_id: BookId, override_id: i64) -> Result<()> {
        self.block_on(self.shared.library.remove_override(book_id, override_id))?;
        self.shared.invalidate(book_id);
        Ok(())
    }

    /// Replaces the text of the page containing `key`.
    ///
    /// # Errors
    ///
    /// * the page does not exist or storage fails
    pub fn edit_page_text(&self, book_id: BookId, key: ObservationId, text: &str) -> Result<()> {
        let (derived, page) = self.page(book_id, key)?;
        let (base, _) = overview::page_text(&derived, &page);
        self.block_on(self.shared.library.add_text_edit(
            book_id,
            page.best,
            &base,
            text,
            now_ms(),
        ))?;
        self.shared.invalidate(book_id);
        Ok(())
    }

    /// The reconstructed book.
    ///
    /// # Errors
    ///
    /// * the book does not exist or storage fails
    pub fn book_text(&self, book_id: BookId) -> Result<BookText> {
        let book = self.book(book_id)?;
        let derived = self.shared.derived(book_id)?;
        Ok(bocr_text::reconstruct(
            &derived.ordered,
            &book.title,
            book.author.as_deref(),
            &derived.edits,
        ))
    }

    /// Saved reading position.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn reading_position(&self, book_id: BookId) -> Result<Option<TextAnchor>> {
        Ok(self
            .block_on(self.shared.library.reading_position(book_id))?
            .map(|position| TextAnchor {
                page: position.page,
                offset: position.offset,
            }))
    }

    /// Saves the reading position.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn set_reading_position(&self, book_id: BookId, anchor: TextAnchor) -> Result<()> {
        Ok(
            self.block_on(self.shared.library.set_reading_position(ReadingPosition {
                book_id,
                page: anchor.page,
                offset: anchor.offset,
                updated_at_ms: now_ms(),
            }))?,
        )
    }

    /// Writes the book to `out` in `format`.
    ///
    /// # Errors
    ///
    /// * the book does not exist, or storage/encoding/writing fails
    pub fn export(&self, book_id: BookId, format: ExportFormat, out: &Path) -> Result<()> {
        crate::export::export(self, book_id, format, out)
    }

    /// Installed voices.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn voices(&self) -> Result<Vec<VoiceRecord>> {
        Ok(self.block_on(self.shared.library.voices())?)
    }

    /// Imports a voice from a directory or archive.
    ///
    /// # Errors
    ///
    /// * the layout is not recognized, copying fails, or storage fails
    pub fn import_voice(&self, path: &Path) -> Result<VoiceRecord> {
        crate::voices::import(self, path)
    }

    /// Removes a voice and its files.
    ///
    /// # Errors
    ///
    /// * storage fails
    pub fn remove_voice(&self, voice_id: i64) -> Result<()> {
        crate::voices::remove(self, voice_id)
    }

    /// Loads a voice for synthesis.
    ///
    /// # Errors
    ///
    /// * the voice does not exist, neural TTS is unavailable, or loading fails
    pub fn load_voice(&self, voice_id: i64) -> Result<crate::voices::Voice> {
        crate::voices::load(self, voice_id)
    }

    /// Storage directory.
    #[must_use]
    pub fn storage_dir(&self) -> &Path {
        &self.shared.config.storage_dir
    }
}
