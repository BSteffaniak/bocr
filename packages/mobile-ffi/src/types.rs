//! Records and enums exchanged with Kotlin. Names carry an `Ffi` suffix.

/// Errors surfaced to Kotlin as `BocrFfiException`.
#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum BocrFfiError {
    /// Database or file storage failed.
    #[error("storage: {detail}")]
    Storage {
        /// Details.
        detail: String,
    },
    /// A book, page or record does not exist.
    #[error("not found: {detail}")]
    NotFound {
        /// Details.
        detail: String,
    },
    /// OCR or image processing failed.
    #[error("recognition: {detail}")]
    Recognition {
        /// Details.
        detail: String,
    },
    /// The caller passed an invalid argument.
    #[error("invalid argument: {detail}")]
    InvalidArgument {
        /// Details.
        detail: String,
    },
    /// Text-to-speech failed or is unavailable.
    #[error("speech: {detail}")]
    Speech {
        /// Details.
        detail: String,
    },
    /// Export failed.
    #[error("export: {detail}")]
    Export {
        /// Details.
        detail: String,
    },
    /// An internal invariant failed.
    #[error("internal: {detail}")]
    Internal {
        /// Details.
        detail: String,
    },
}

/// A book.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct BookFfi {
    /// Id.
    pub id: i64,
    /// Title.
    pub title: String,
    /// Author.
    pub author: Option<String>,
    /// Created, ms since epoch.
    pub created_at_ms: i64,
    /// Last change, ms since epoch.
    pub updated_at_ms: i64,
}

/// A library list entry.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct BookSummaryFfi {
    /// The book.
    pub book: BookFfi,
    /// Physical pages captured.
    pub page_count: u32,
    /// Pages in the numbered range not captured (unacknowledged).
    pub missing_count: u32,
    /// Fix-list length.
    pub issue_count: u32,
    /// Cover image (a stored page JPEG), if any.
    pub cover_image_path: Option<String>,
    /// Reading progress 0-1.
    pub progress: f32,
}

/// Page of a camera frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum PageSideFfi {
    /// One page fills the region.
    Single,
    /// Left page of a spread.
    Left,
    /// Right page of a spread.
    Right,
}

/// A quadrilateral in normalized (0-1) coordinates of the upright frame.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct QuadFfi {
    /// x0, y0, x1, y1, x2, y2, x3, y3: top-left, top-right, bottom-right, bottom-left.
    pub points: Vec<f32>,
}

/// State of a page outline on the scan overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum RegionStateFfi {
    /// Page found, waiting for it to steady (gray, dashed).
    Settling,
    /// Steady and capturable; a capture will be requested (amber).
    Ready,
    /// Still requested or being processed (amber pulse).
    Processing,
    /// Captured, and the page looks complete: move on (green, with label).
    Accepted,
    /// Captured, but the page is still incomplete or poorly read: show the
    /// rest of it (blue, with label).
    Partial,
    /// Not capturable right now; see hint (red).
    Rejected,
}

/// Why a region can't be captured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum CaptureHintFfi {
    /// Motion or blur.
    HoldStill,
    /// Glare over text.
    ReduceGlare,
    /// Page cut off.
    MoveBack,
    /// Text too small.
    MoveCloser,
    /// Something covers the text.
    Occluded,
    /// Too dark.
    TooDark,
}

/// Overlay state of one page region.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct RegionFeedbackFfi {
    /// Which page.
    pub side: PageSideFfi,
    /// Outline.
    pub quad: QuadFfi,
    /// Overlay state.
    pub state: RegionStateFfi,
    /// Most important problem, when `state` is `Rejected`.
    pub hint: Option<CaptureHintFfi>,
    /// Advice that does not block capture (glare, cut off, small text, a
    /// finger in the way).
    pub tip: Option<CaptureHintFfi>,
    /// Parts of this page still unread by any shot (outlines in the frame), to
    /// shade on the preview.
    pub missing: Vec<QuadFfi>,
    /// Where the unread part is, in words ("left side").
    pub where_missing: Option<String>,
    /// Page label once known, e.g. `"142"`.
    pub label: Option<String>,
}

/// Result of analyzing one preview frame.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct FrameFeedbackFfi {
    /// Page regions to draw.
    pub regions: Vec<RegionFeedbackFfi>,
    /// When set, take a full-resolution still now and submit it with this trigger id.
    pub capture_request: Option<u64>,
    /// Pages waiting for full OCR.
    pub pending_ocr: u32,
    /// Whether the frame shows an open two-page spread.
    pub is_spread: bool,
    /// Whether the camera is steady.
    pub steady: bool,
    /// Automatic capture is paused until reading earlier photos catches up.
    pub backlogged: bool,
}

/// Page quality grade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum GradeFfi {
    /// Needs a rescan.
    Poor,
    /// Readable with errors.
    Acceptable,
    /// Clean.
    Good,
}

/// State of one cell in the coverage bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum CoverageStateFfi {
    /// Captured, good.
    Good,
    /// Captured, acceptable.
    Acceptable,
    /// Captured, poor.
    Poor,
    /// Not captured.
    Missing,
    /// Acknowledged as intentionally absent.
    Acknowledged,
}

/// One page position in the coverage bar.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct CoverageCellFfi {
    /// Page label (or `"?"` for unlabeled pages).
    pub label: String,
    /// State.
    pub state: CoverageStateFfi,
    /// Page key when captured.
    pub page_key: Option<i64>,
}

/// The book's capture coverage.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct CoverageFfi {
    /// Cells in book order.
    pub cells: Vec<CoverageCellFfi>,
    /// Pages captured.
    pub captured: u32,
    /// Pages missing (unacknowledged).
    pub missing: u32,
    /// Fix-list length.
    pub issues: u32,
}

/// Something that happened in the background during scanning.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum ScanEventFfi {
    /// The fast margin pass read a still region (instant feedback).
    QuickRead {
        /// Still trigger id.
        trigger_id: u64,
        /// Region.
        side: PageSideFfi,
        /// Page label, if read.
        label: Option<String>,
    },
    /// Full OCR finished and the page was stored.
    PageAccepted {
        /// Stored observation.
        observation_id: i64,
        /// Page label, if known.
        label: Option<String>,
        /// Grade of this shot.
        grade: GradeFfi,
        /// Whether this shot improved an already captured page.
        improved: bool,
        /// Whether the page had already been captured.
        duplicate: bool,
        /// Whether the page (all its shots so far) looks complete and well
        /// read, so the user can move on.
        complete: bool,
        /// Estimated share of the page's text captured so far (0-100), when
        /// known.
        completeness_percent: Option<u8>,
        /// Lines (all shots of the page fused) that still do not read reliably.
        unclear_lines: u32,
    },
    /// A captured page turned out poor and should be rescanned.
    PageNeedsAttention {
        /// Stored observation.
        observation_id: i64,
        /// Page label, if known.
        label: Option<String>,
        /// Human-readable reasons.
        reasons: Vec<String>,
    },
    /// A still could not be processed.
    CaptureFailed {
        /// Still trigger id.
        trigger_id: u64,
        /// Details.
        message: String,
    },
    /// Coverage changed.
    CoverageChanged {
        /// New coverage.
        coverage: CoverageFfi,
    },
    /// A photo did not show what the preview did (camera not settled, phone
    /// moved); it was dropped and the view is taken again.
    StillRetaken {
        /// Still trigger id.
        trigger_id: u64,
        /// What differed (for logs).
        reason: String,
    },
    /// The targeted page was captured.
    TargetFound {
        /// Its label.
        label: String,
    },
}

/// Why a page is where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum PlacementFfi {
    /// User pinned.
    Pinned,
    /// Printed or user-set number.
    Number,
    /// Corrected number.
    CorrectedNumber,
    /// Text continuity.
    Continuity,
    /// Capture order.
    CaptureOrder,
}

/// A captured page in the review grid.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct PageSlotFfi {
    /// Page key.
    pub key: i64,
    /// Label, if known.
    pub label: Option<String>,
    /// Whether the label was inferred.
    pub label_inferred: bool,
    /// Placement reason.
    pub placement: PlacementFfi,
    /// Position confidence 0-1.
    pub confidence: f32,
    /// Best grade.
    pub grade: GradeFfi,
    /// Number of shots of this page.
    pub shot_count: u32,
    /// Best shot.
    pub best_observation: i64,
    /// Image of the best shot.
    pub image_path: Option<String>,
    /// First ~160 characters of the page text.
    pub preview: String,
}

/// What a missing page probably is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum MissingKindFfi {
    /// Text is missing.
    LikelyText,
    /// Probably blank or an illustration.
    LikelyBlank,
    /// Unknown.
    Unknown,
}

/// An entry in the page sequence.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum SlotFfi {
    /// A captured page.
    Page {
        /// The page.
        page: PageSlotFfi,
    },
    /// A missing page.
    Missing {
        /// Its label.
        label: String,
        /// What it probably is.
        kind: MissingKindFfi,
        /// Acknowledged by the user.
        acknowledged: bool,
    },
}

/// Fix-list issue kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum IssueKindFfi {
    /// A page is missing.
    Missing,
    /// A page's best shot is poor or acceptable.
    LowQuality,
    /// A page's position is a guess.
    UncertainOrder,
    /// Two pages claim the same number.
    DuplicateLabel,
    /// User corrections contradict.
    OverrideConflict,
}

/// A fix-list entry.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct IssueFfi {
    /// Kind.
    pub kind: IssueKindFfi,
    /// Page concerned, if one.
    pub page_key: Option<i64>,
    /// Page label concerned, if known.
    pub label: Option<String>,
    /// Human-readable description.
    pub message: String,
}

/// Review state of a book.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct BookOverviewFfi {
    /// The book.
    pub book: BookFfi,
    /// Pages and gaps in order.
    pub slots: Vec<SlotFfi>,
    /// Fix list, most important first.
    pub issues: Vec<IssueFfi>,
    /// Coverage bar.
    pub coverage: CoverageFfi,
}

/// A recognized word with its box in the page image.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct DetailWordFfi {
    /// Text.
    pub text: String,
    /// Confidence 0-100.
    pub confidence: f32,
    /// Left px.
    pub left: i32,
    /// Top px.
    pub top: i32,
    /// Right px.
    pub right: i32,
    /// Bottom px.
    pub bottom: i32,
}

/// A recognized line of the best shot.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct DetailLineFfi {
    /// Text.
    pub text: String,
    /// Confidence 0-100.
    pub confidence: f32,
    /// Words.
    pub words: Vec<DetailWordFfi>,
}

/// One capture of a page.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ShotFfi {
    /// Observation id.
    pub observation_id: i64,
    /// Stored image, if kept.
    pub image_path: Option<String>,
    /// Grade.
    pub grade: GradeFfi,
    /// Quality score 0-1.
    pub score: f32,
    /// Capture time, ms since epoch.
    pub captured_at_ms: i64,
    /// Whether this is the page's best shot.
    pub is_best: bool,
}

/// Everything about one page for the detail screen.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct PageDetailFfi {
    /// The page.
    pub page: PageSlotFfi,
    /// Best shot image.
    pub image_path: Option<String>,
    /// Image width px.
    pub image_width: u32,
    /// Image height px.
    pub image_height: u32,
    /// Lines of the best shot with word boxes (image coordinates).
    pub lines: Vec<DetailLineFfi>,
    /// Fused (or user-edited) page text.
    pub text: String,
    /// Whether `text` is a user edit.
    pub edited: bool,
    /// All shots.
    pub shots: Vec<ShotFfi>,
    /// Quality issues of the best shot, human-readable.
    pub quality_notes: Vec<String>,
}

/// A user correction, listed for undo.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct OverrideFfi {
    /// Id.
    pub id: i64,
    /// Human-readable description.
    pub description: String,
}

/// A position in the book.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct AnchorFfi {
    /// Page key.
    pub page: i64,
    /// Character offset in the page's text.
    pub offset: u32,
}

/// A sentence (TTS unit).
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct SentenceFfi {
    /// Where it starts.
    pub anchor: AnchorFfi,
    /// Text.
    pub text: String,
    /// OCR confidence 0-100.
    pub confidence: f32,
}

/// A block of chapter content.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum BlockFfi {
    /// A paragraph.
    Paragraph {
        /// Sentences.
        sentences: Vec<SentenceFfi>,
    },
    /// A missing page.
    Gap {
        /// Label of the missing page.
        label: String,
        /// Acknowledged.
        acknowledged: bool,
    },
    /// Scene break.
    SceneBreak,
}

/// A chapter.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ChapterFfi {
    /// Title, if detected.
    pub title: Option<String>,
    /// Content.
    pub blocks: Vec<BlockFfi>,
}

/// The reconstructed book.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct BookTextFfi {
    /// Title.
    pub title: String,
    /// Author.
    pub author: Option<String>,
    /// Chapters.
    pub chapters: Vec<ChapterFfi>,
}

/// Export formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum ExportFormatFfi {
    /// Plain UTF-8 text.
    PlainText,
    /// Markdown.
    Markdown,
    /// EPUB 3.
    Epub,
    /// Searchable PDF (page images + invisible text).
    Pdf,
}

/// An installed neural voice.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct VoiceFfi {
    /// Id.
    pub id: i64,
    /// Display name.
    pub name: String,
    /// Engine kind (`"vits"`, `"kokoro"`, `"matcha"`).
    pub kind: String,
    /// Number of speakers.
    pub speakers: u32,
}
