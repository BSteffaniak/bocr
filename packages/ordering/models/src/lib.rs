#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Observation, override and ordered-book types for bocr.
//!
//! The ordering engine is a pure function:
//! `(observations, overrides) -> OrderedBook`. Observations are immutable
//! records of one page captured once; physical pages ("clusters") are
//! derived. A cluster is identified by its **key**: the smallest observation
//! id among its members, so keys are stable as long as membership is.
//! User overrides always target observation ids, never cluster keys, so they
//! survive re-clustering.

use bocr_ocr_models::{BBox, OcrLine, PageLabel, PrintedPageNumber, QualityGrade};
use serde::{Deserialize, Serialize};

/// Identifier of a stored observation (database row id).
pub type ObservationId = i64;

/// Identifier of a derived physical page: its smallest member observation id.
pub type PageKey = ObservationId;

/// Which page of a two-page spread an observation came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpreadSide {
    /// Single page capture.
    #[default]
    Single,
    /// Left page (verso, even-numbered).
    Left,
    /// Right page (recto, odd-numbered).
    Right,
}

/// One page captured once, as the ordering engine sees it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    /// Stable id.
    pub id: ObservationId,
    /// Global capture sequence number within the book (monotonic).
    pub seq: u64,
    /// Scan session the capture belongs to.
    pub session_id: i64,
    /// Observations cut from the same still share this id (spread partners).
    pub still_id: i64,
    /// Spread side.
    pub side: SpreadSide,
    /// Page number read from the margins, if any.
    pub printed_number: Option<PrintedPageNumber>,
    /// Running header text, if any.
    pub header_text: Option<String>,
    /// Body lines (headers, footers and page numbers removed) with confidences.
    pub body: Vec<OcrLine>,
    /// Quality score 0-1 (best shot selection).
    pub quality_score: f32,
    /// Quality grade.
    pub grade: QualityGrade,
    /// Areas of the page this shot did not see (hand, fingers), in pixels of the page
    /// image the body line boxes refer to.
    #[serde(default)]
    pub occluded: Vec<BBox>,
    /// Size (width, height) of the page image the line boxes and `occluded` refer to
    /// (`(0, 0)`: unknown).
    #[serde(default)]
    pub page_size: (u32, u32),
    /// Version of the pipeline that read this shot (0: unknown / oldest). When
    /// a page has shots from the newest version present on it, older shots
    /// still count for identity but not for its text.
    #[serde(default)]
    pub pipeline_version: u32,
}

impl Observation {
    /// Body text with lines joined by newlines.
    #[must_use]
    pub fn body_text(&self) -> String {
        self.body
            .iter()
            .map(OcrLine::text)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// A user correction. Overrides are hard constraints for the solver.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrderOverride {
    /// Stable id (database row id); later ids win when overrides conflict on
    /// the same target, and conflicts are reported as issues.
    pub id: i64,
    /// The correction.
    pub kind: OverrideKind,
}

/// The kinds of user correction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverrideKind {
    /// Place the page containing `target` immediately after the page containing
    /// `anchor` (`anchor = None` places it first).
    PlaceAfter {
        /// Observation whose page moves.
        target: ObservationId,
        /// Observation whose page it follows.
        anchor: Option<ObservationId>,
    },
    /// The page containing `target` has this page number (fixes misreads,
    /// labels unnumbered pages).
    SetLabel {
        /// Observation whose page is labeled.
        target: ObservationId,
        /// The label.
        label: PageLabel,
    },
    /// Remove the page containing `target` from the book (junk capture).
    Exclude {
        /// Observation whose page is excluded.
        target: ObservationId,
    },
    /// `target` is not the same physical page as the rest of its cluster.
    Detach {
        /// Observation to split off into its own page.
        target: ObservationId,
    },
    /// `target` and `other` are the same physical page.
    Merge {
        /// One observation.
        target: ObservationId,
        /// Another observation of the same page.
        other: ObservationId,
    },
    /// Use `target` as the image and base text of its page.
    PreferShot {
        /// The preferred observation.
        target: ObservationId,
    },
    /// The page with this label is intentionally absent (blank, illustration,
    /// or simply not wanted); stop reporting it as missing.
    AcknowledgeMissing {
        /// The missing label.
        label: PageLabel,
    },
}

/// Why a page is where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Placement {
    /// User pinned it.
    Pinned,
    /// Its printed (or user-set) page number.
    Number,
    /// Inferred: printed number was corrected using neighbors (parity, spread partner).
    CorrectedNumber,
    /// Inferred from text flowing across the page boundary.
    Continuity,
    /// Fallback: the order pages were captured in.
    CaptureOrder,
}

/// One line of a page's fused text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FusedLine {
    /// Text of the line.
    pub text: String,
    /// Confidence 0-100.
    pub confidence: f32,
    /// Observation the line was taken from.
    pub source: ObservationId,
    /// Index of the line within that observation's `body`.
    pub source_line: u32,
    /// Plausibility 0-1 of the fused reading (`bocr_lexicon::assess_line` over its words).
    pub plausibility: f32,
    /// Whether the fused line is probably still misread: implausible words, low confidence,
    /// or (when every shot that contributed it had one) a layout problem such as a hole or
    /// mixed rows. Not suspect, whatever its words look like (rare names, footnote digits),
    /// when enough shots read it the same, confidently and without layout problems (see
    /// `bocr_ordering::CONSENSUS_SHOTS`).
    pub suspect: bool,
    /// Whether the line's text still continues before its first word into an area no shot
    /// saw (hand, frame edge): its start is missing, not absent.
    #[serde(default)]
    pub cut_start: bool,
    /// Whether the line's text still continues after its last word into an area no shot saw.
    #[serde(default)]
    pub cut_end: bool,
    /// Every shot line this fused line was read from (aligned and merged into it), ascending.
    #[serde(default)]
    pub readings: Vec<LineRef>,
}

impl FusedLine {
    /// Whether the line is read cleanly and completely: not suspect and not cut at either end.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        !self.suspect && !self.cut_start && !self.cut_end
    }
}

/// One body line of one observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LineRef {
    /// The observation.
    pub observation: ObservationId,
    /// Index of the line within the observation's `body`.
    pub line: u32,
}

/// A rectangle in normalized image coordinates: 0-1 of the image's width (`x`) and height
/// (`y`), origin top left, `x0 <= x1` and `y0 <= y1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NormRect {
    /// Left edge.
    pub x0: f32,
    /// Top edge.
    pub y0: f32,
    /// Right edge.
    pub x1: f32,
    /// Bottom edge.
    pub y1: f32,
}

impl NormRect {
    /// Width (`x1 - x0`).
    #[must_use]
    pub fn width(&self) -> f32 {
        self.x1 - self.x0
    }

    /// Height (`y1 - y0`).
    #[must_use]
    pub fn height(&self) -> f32 {
        self.y1 - self.y0
    }

    /// Area (`width * height`).
    #[must_use]
    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }
}

/// Coarse location of unread text on a page, for guidance such as "move your hand off the
/// left side".
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PageRegion {
    /// Left third of the page width.
    Left,
    /// Right third of the page width.
    Right,
    /// Top third of the page height.
    Top,
    /// Bottom third of the page height.
    Bottom,
    /// The middle of the page.
    Middle,
}

/// What of one page is still unread, in the frame of its most recent shot.
///
/// Computed by `bocr_ordering::page_coverage(page, observations, completeness)`; see there for
/// exactly what counts as missing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PageCoverage {
    /// Whether the page needs no more shots: it has lines, none still cut at an end, every
    /// suspect line was seen unobstructed by at least two shots (see `unreadable_lines`), no
    /// place of it that may hold text was hidden in every shot, and it is complete (both
    /// ends seen, or its completeness estimate when known).
    pub done: bool,
    /// The shot `missing` refers to: the page's most recent shot (highest capture sequence
    /// number), whose framing matches the live view best.
    pub reference: ObservationId,
    /// Areas of the reference shot's page image whose text is not read cleanly by any shot
    /// yet, normalized by its `page_size`, sorted top to bottom (they may overlap). Empty
    /// when `done`; also empty when the reference shot has no known page size or read none
    /// of the page's lines, or when only the completeness estimate is short.
    pub missing: Vec<NormRect>,
    /// Where `missing` lies, most area first (empty when nothing is missing).
    pub where_missing: Vec<PageRegion>,
    /// Indices into the page's `lines` of lines still suspect although at least two shots
    /// saw them unobstructed: probably misread, but another shot will not read them better.
    /// They are not in `missing` and do not keep the page from `done` ("done, N lines may
    /// be wrong"). Ascending.
    #[serde(default)]
    pub unreadable_lines: Vec<u32>,
}

/// A physical page derived from one or more observations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageSlot {
    /// Cluster key (smallest member observation id).
    pub key: PageKey,
    /// Member observations, ascending.
    pub members: Vec<ObservationId>,
    /// Observation used for the image (best quality, or user-preferred).
    pub best: ObservationId,
    /// Resolved page label, if known.
    pub label: Option<PageLabel>,
    /// Whether `label` was inferred rather than read or set.
    pub label_inferred: bool,
    /// How the position was determined.
    pub placement: Placement,
    /// Confidence 0-1 in this position.
    pub confidence: f32,
    /// Best grade among members.
    pub grade: QualityGrade,
    /// Line-level fusion of all member shots, in reading order.
    pub lines: Vec<FusedLine>,
    /// Number of `lines` that are [`FusedLine::suspect`] after fusing all shots.
    pub suspect_lines: u32,
    /// Whether some shot that contributed text showed the top of the page above its first
    /// line: a running head or page number at the top, or the margin above the first line
    /// inside its page image and not under a hand. Nothing of the page lies above `lines`.
    #[serde(default)]
    pub top_seen: bool,
    /// Whether some shot that contributed text showed the bottom of the page below its last
    /// line: the page number at the bottom, or the margin below the last line inside its
    /// page image and not under a hand. Nothing of the page lies below `lines`.
    #[serde(default)]
    pub bottom_seen: bool,
}

impl PageSlot {
    /// Fused text with lines joined by newlines.
    #[must_use]
    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// What a missing page probably is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MissingKind {
    /// The neighbors' text does not connect: real text is missing.
    LikelyText,
    /// The neighbors' text connects: probably a blank page or illustration.
    LikelyBlank,
    /// Cannot tell.
    Unknown,
}

/// An entry in the book's page sequence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Slot {
    /// A captured page.
    Page(PageSlot),
    /// A page whose number falls inside the captured range but was never captured.
    Missing {
        /// The missing label.
        label: PageLabel,
        /// What it probably is.
        kind: MissingKind,
        /// Whether the user acknowledged it as intentionally absent.
        acknowledged: bool,
    },
}

/// A problem the user should look at.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Issue {
    /// A page in the numbered range was never captured.
    Missing {
        /// Missing label.
        label: PageLabel,
        /// What it probably is.
        kind: MissingKind,
    },
    /// A page's best shot is not good enough.
    LowQuality {
        /// The page.
        key: PageKey,
        /// Its grade.
        grade: QualityGrade,
    },
    /// The page's position is a weak guess.
    UncertainOrder {
        /// The page.
        key: PageKey,
        /// Confidence 0-1.
        confidence: f32,
    },
    /// Different pages claim the same number.
    DuplicateLabel {
        /// The contested label.
        label: PageLabel,
        /// The pages claiming it.
        keys: Vec<PageKey>,
    },
    /// User overrides contradict each other; later ones were applied.
    OverrideConflict {
        /// The conflicting override ids.
        overrides: Vec<i64>,
    },
}

impl Issue {
    /// The page this issue concerns, if it is about one page.
    #[must_use]
    pub const fn page_key(&self) -> Option<PageKey> {
        match self {
            Self::LowQuality { key, .. } | Self::UncertainOrder { key, .. } => Some(*key),
            _ => None,
        }
    }
}

/// The solved book: pages in order, gaps, and issues.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OrderedBook {
    /// Pages and gaps in reading order. Excluded pages are omitted.
    pub slots: Vec<Slot>,
    /// Problems for the fix list, most important first.
    pub issues: Vec<Issue>,
    /// Mostly unreadable shots (heavy smear, blur, curl) that joined no page: set aside,
    /// not in `slots` and not used for labels, order or gaps. Ascending. Show them in
    /// review ("N unreadable shots"); a user override naming one places it as usual.
    #[serde(default)]
    pub unplaced: Vec<ObservationId>,
}

impl OrderedBook {
    /// Captured pages in order.
    pub fn pages(&self) -> impl Iterator<Item = &PageSlot> {
        self.slots.iter().filter_map(|slot| match slot {
            Slot::Page(page) => Some(page),
            Slot::Missing { .. } => None,
        })
    }

    /// The page containing `observation`, if any.
    #[must_use]
    pub fn page_of(&self, observation: ObservationId) -> Option<&PageSlot> {
        self.pages()
            .find(|page| page.members.binary_search(&observation).is_ok())
    }
}
