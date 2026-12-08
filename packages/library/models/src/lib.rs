#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Persistent library record types for bocr.

use bocr_ocr_models::{PageReading, QuickReading};
use bocr_ordering_models::{ObservationId, OrderOverride, PageKey};
use bocr_vision_models::{FrameMetrics, PageSide, Quad};
use serde::{Deserialize, Serialize};

/// Identifier of a book.
pub type BookId = i64;

/// Identifier of a scan session.
pub type SessionId = i64;

/// A book in the library.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Book {
    /// Id.
    pub id: BookId,
    /// Title.
    pub title: String,
    /// Author, if entered.
    pub author: Option<String>,
    /// Creation time, milliseconds since the Unix epoch.
    pub created_at_ms: i64,
    /// Last modification time (capture, edit, override), milliseconds since the epoch.
    pub updated_at_ms: i64,
    /// Observation whose image is the cover, if chosen.
    pub cover: Option<ObservationId>,
}

/// A period of scanning (start to pause/stop).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanSession {
    /// Id.
    pub id: SessionId,
    /// Book scanned.
    pub book_id: BookId,
    /// Start, ms since epoch.
    pub started_at_ms: i64,
    /// End, ms since epoch; `None` while running (or after a crash).
    pub ended_at_ms: Option<i64>,
}

/// A new observation to store (before it has an id).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NewObservation {
    /// Book.
    pub book_id: BookId,
    /// Session.
    pub session_id: SessionId,
    /// Observations cut from the same still share this id.
    pub still_id: i64,
    /// Capture time, ms since epoch.
    pub captured_at_ms: i64,
    /// Which page of the still.
    pub side: PageSide,
    /// Outline in the still, normalized.
    pub quad: Quad,
    /// Still-region quality metrics.
    pub metrics: FrameMetrics,
    /// Encoded rectified page image (JPEG) to store, if kept.
    pub image_jpeg: Option<Vec<u8>>,
    /// Fast margin pass result, if it ran.
    pub quick: Option<QuickReading>,
}

/// A stored observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredObservation {
    /// Id.
    pub id: ObservationId,
    /// Book.
    pub book_id: BookId,
    /// Session.
    pub session_id: SessionId,
    /// Global capture order within the book.
    pub seq: u64,
    /// Observations cut from the same still share this id.
    pub still_id: i64,
    /// Capture time, ms since epoch.
    pub captured_at_ms: i64,
    /// Which page of the still.
    pub side: PageSide,
    /// Outline in the still, normalized.
    pub quad: Quad,
    /// Still-region quality metrics.
    pub metrics: FrameMetrics,
    /// Absolute path of the stored page image, if kept.
    pub image_path: Option<String>,
    /// Fast margin pass result, if it ran.
    pub quick: Option<QuickReading>,
    /// Full OCR result, once it finished.
    pub reading: Option<PageReading>,
}

/// A user edit of a page's text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextEdit {
    /// Id.
    pub id: i64,
    /// Book.
    pub book_id: BookId,
    /// Observation the edited page contained when edited (resolves to its page).
    pub target: ObservationId,
    /// The fused page text the edit was made against.
    pub base_text: String,
    /// The replacement page text.
    pub text: String,
    /// Edit time, ms since epoch.
    pub created_at_ms: i64,
}

/// Where the user is in a book (reading and listening share it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadingPosition {
    /// Book.
    pub book_id: BookId,
    /// Page.
    pub page: PageKey,
    /// Character offset into the page's cleaned text.
    pub offset: u32,
    /// Update time, ms since epoch.
    pub updated_at_ms: i64,
}

/// An installed neural TTS voice.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceRecord {
    /// Id.
    pub id: i64,
    /// Display name.
    pub name: String,
    /// Engine kind, e.g. `"vits"` or `"kokoro"`.
    pub engine: String,
    /// Absolute directory holding the voice files.
    pub path: String,
    /// Engine-specific settings as JSON.
    pub settings_json: String,
}

/// Book with derived counts for the library list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BookSummary {
    /// The book.
    pub book: Book,
    /// Number of stored observations.
    pub observation_count: u64,
    /// Path of the cover image, if any.
    pub cover_image_path: Option<String>,
}

/// Everything the ordering engine needs, loaded in one call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BookSnapshot {
    /// The book.
    pub book: Book,
    /// All observations, ascending by id.
    pub observations: Vec<StoredObservation>,
    /// All overrides, ascending by id.
    pub overrides: Vec<OrderOverride>,
    /// All text edits, ascending by id.
    pub edits: Vec<TextEdit>,
}
