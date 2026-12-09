#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Tesseract engine pool, page-number parsing and page quality grading for bocr.
//!
//! * [`OcrPool`] owns lazily created, reused Tesseract engines: a dedicated fast engine for
//!   [`OcrPool::quick_read`] (header/footer strips only, instant scan feedback) and
//!   `workers` best-model engines for [`OcrPool::full_read`].
//! * [`interpret`], [`parse_page_number`] and [`grade`] are pure functions over
//!   [`PageOcr`](bocr_ocr_models::PageOcr), testable without Tesseract.
//! * [`assess_line`] and [`check_text`] detect garbled lines (implausible words, holes,
//!   mixed rows); [`TextCheck::is_clean`] says whether a page's text is good enough to stop
//!   asking for it.

use std::path::PathBuf;

mod assess;
mod columns;
#[cfg(test)]
mod fixtures;
mod layout;
mod number;
mod occlusion;
mod pool;
mod quality;
mod scale;
mod straighten;
#[cfg(feature = "testing")]
pub mod testing;

pub use assess::{
    HOLE_GAPS, HOLE_HEIGHTS, JUMP_HEIGHTS, MIN_COLUMN_LINES, SAME_ROW_OVERLAP, TextCheck,
    assess_line, check_text, layout_suspects, layout_suspects_with,
};
pub use bocr_lexicon::LineAssessment;
pub use columns::NEIGHBOUR_STRIP_WIDTH;
pub use layout::{
    HEADING_HEIGHT, ISOLATION_PITCHES, MARGIN_ZONE, MAX_MARGIN_WORDS, MIN_NUMBER_CONFIDENCE,
    MIN_REPAIRED_NUMBER_CONFIDENCE, MIN_TITLE_NUMBER_CONFIDENCE, NOISE_CONFIDENCE,
    NUMBER_ISOLATION_PITCHES, RUNNING_TITLE_CAPITALS, RUNNING_TITLE_ZONE, SHORT_ISOLATION_PITCHES,
    SHORT_ROW_WORDS, interpret, interpret_with,
};
pub use number::{MAX_ARABIC, MAX_ROMAN, parse_page_number};
pub use occlusion::{
    ADJACENT_HEIGHTS, MARGIN_DEBRIS_HEIGHTS, MIN_COVERED, OCCLUDER_PAD_HEIGHTS, SOUND_CONFIDENCE,
    TRUSTED_COVER, apply_occlusion, mark_edge_cuts, trim_margin_debris, trusted_occluders,
};
pub use pool::{
    JUNK_CONFIDENCE, OcrPool, PRE_STRAIGHTEN_PITCHES, PageLayout, QUICK_STRIP, ReadOptions,
    ReadTimings, TARGET_X_HEIGHT,
};
pub use quality::{
    ACCEPTABLE_SCORE, BLURRY_SHARPNESS, GARBLED_RATIO, GLARE_FRACTION, GOOD_SCORE,
    LITTLE_TEXT_WORDS, LOW_CONFIDENCE, MIN_CHECKED_LEN, SUSPECT_LINES_GARBLED, SUSPECT_LINES_POOR,
    UNUSABLE_CONFIDENCE, grade, grade_with,
};
pub use scale::{estimate_x_height, resize};
pub use straighten::{
    DUPLICATE_FRACTION, MIN_DUPLICATE_WORDS, MIN_TALL_LINES, Straightening, TALL_LINE_HEIGHTS,
    TALL_LINES_FRACTION, TracedRows, is_fragmented, trace_rows,
};

/// Errors from OCR.
#[derive(Debug, thiserror::Error)]
pub enum OcrError {
    /// Tesseract failed to create, initialize or run an engine.
    #[error(transparent)]
    Tesseract(#[from] bcode_tesseract_ocr::Error),
    /// The pool configuration is invalid.
    #[error("invalid OCR configuration: {0}")]
    Config(String),
    /// The image is empty, too large, or its buffer does not match its size.
    #[error("invalid page image {width}x{height}")]
    InvalidImage {
        /// Image width.
        width: u32,
        /// Image height.
        height: u32,
    },
}

/// Configuration of an [`OcrPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcrConfig {
    /// Directory containing `<language>.traineddata`; `None` uses the traineddata embedded in
    /// the binary (`eng`, `tessdata_best`, on host builds).
    pub tessdata_dir: Option<PathBuf>,
    /// Language of the quick margin pass. On Android `"eng_fast"` (`eng_fast.traineddata`);
    /// default `"eng"`.
    pub fast_language: String,
    /// Language of the full pass; default `"eng"`.
    pub best_language: String,
    /// Number of full-pass engines; default `max(1, available_parallelism - 2)`.
    pub workers: usize,
}

impl Default for OcrConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        Self {
            tessdata_dir: None,
            fast_language: "eng".to_string(),
            best_language: "eng".to_string(),
            workers: cores.saturating_sub(2).max(1),
        }
    }
}
