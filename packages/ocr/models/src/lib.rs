#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! OCR result, page-number and quality types for bocr.
//!
//! Pixel coordinates refer to the rectified page image the OCR ran on.

use serde::{Deserialize, Serialize};

/// An axis-aligned box in page-image pixels (`right`/`bottom` exclusive).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BBox {
    /// Left edge.
    pub left: i32,
    /// Top edge.
    pub top: i32,
    /// Right edge (exclusive).
    pub right: i32,
    /// Bottom edge (exclusive).
    pub bottom: i32,
}

impl BBox {
    /// Width in pixels.
    #[must_use]
    pub const fn width(&self) -> i32 {
        self.right - self.left
    }

    /// Height in pixels.
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.bottom - self.top
    }

    /// Smallest box containing both.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }
}

/// A recognized word.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrWord {
    /// UTF-8 text.
    pub text: String,
    /// Confidence 0-100.
    pub confidence: f32,
    /// Bounds in page pixels.
    pub bbox: BBox,
}

/// A recognized text line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrLine {
    /// Words in reading order.
    pub words: Vec<OcrWord>,
    /// Line confidence 0-100.
    pub confidence: f32,
    /// Bounds in page pixels.
    pub bbox: BBox,
    /// Paragraph index on the page (Tesseract layout analysis).
    pub paragraph: u32,
    /// Block index on the page.
    pub block: u32,
    /// Whether the line's geometry shows it was misread even if its words look fine: a hole
    /// between words (glare, occlusion), words jumping between text rows (page curl mixed two
    /// lines), or another body line on the same row. Set by OCR interpretation; readings
    /// stored before this check existed load as `false` (text plausibility is still
    /// recomputed from the words).
    #[serde(default)]
    pub layout_suspect: bool,
    /// The line's text continues before its first word into an area this shot did not see
    /// (a hand, the frame or crop edge): the start of the line is missing, not absent.
    #[serde(default)]
    pub cut_start: bool,
    /// The line's text continues after its last word into an area this shot did not see.
    #[serde(default)]
    pub cut_end: bool,
}

impl OcrLine {
    /// Words joined by single spaces.
    #[must_use]
    pub fn text(&self) -> String {
        self.words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Full OCR output for one page image.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PageOcr {
    /// Width of the page image in pixels.
    pub width: u32,
    /// Height of the page image in pixels.
    pub height: u32,
    /// Lines in reading order (including headers/footers).
    pub lines: Vec<OcrLine>,
    /// Mean word confidence 0-100.
    pub mean_confidence: f32,
}

impl PageOcr {
    /// All lines joined by newlines.
    #[must_use]
    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(OcrLine::text)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// How a page number is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum NumeralStyle {
    /// Roman numerals (front matter: i, ii, xiv).
    Roman,
    /// Arabic numerals (1, 2, 142).
    Arabic,
}

/// A page label: number plus numeral style. Roman pages sort before Arabic ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PageLabel {
    /// Numeral style (sorts first: Roman before Arabic).
    pub style: NumeralStyle,
    /// Numeric value.
    pub value: u32,
}

impl PageLabel {
    /// An Arabic page label.
    #[must_use]
    pub const fn arabic(value: u32) -> Self {
        Self {
            style: NumeralStyle::Arabic,
            value,
        }
    }

    /// A Roman page label.
    #[must_use]
    pub const fn roman(value: u32) -> Self {
        Self {
            style: NumeralStyle::Roman,
            value,
        }
    }

    /// The label that follows this one in the same style.
    #[must_use]
    pub const fn next(self) -> Self {
        Self {
            style: self.style,
            value: self.value + 1,
        }
    }

    /// Whether this is a recto (right-hand, odd) page. Recto pages are odd in
    /// virtually all Western books.
    #[must_use]
    pub const fn is_recto(&self) -> bool {
        self.value % 2 == 1
    }
}

impl std::fmt::Display for PageLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.style {
            NumeralStyle::Arabic => write!(f, "{}", self.value),
            NumeralStyle::Roman => write!(f, "{}", to_roman(self.value)),
        }
    }
}

/// Formats `value` as lowercase Roman numerals (`0` formats as an empty string).
#[must_use]
pub fn to_roman(mut value: u32) -> String {
    const TABLE: [(u32, &str); 13] = [
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ];
    let mut out = String::new();
    for (unit, text) in TABLE {
        while value >= unit {
            out.push_str(text);
            value -= unit;
        }
    }
    out
}

/// Where on the page a margin element was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarginPosition {
    /// Running header (top margin).
    Header,
    /// Footer (bottom margin).
    Footer,
}

/// Horizontal placement of a margin element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HorizontalPosition {
    /// Near the left edge.
    Left,
    /// Centered.
    Center,
    /// Near the right edge.
    Right,
}

/// A page number read from the page's header or footer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrintedPageNumber {
    /// Parsed label.
    pub label: PageLabel,
    /// The raw OCR text it was parsed from.
    pub raw: String,
    /// Confidence 0-1 combining OCR confidence and parse plausibility.
    pub confidence: f32,
    /// Header or footer.
    pub position: MarginPosition,
    /// Left, center or right.
    pub horizontal: HorizontalPosition,
}

/// Overall quality grade of a captured page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QualityGrade {
    /// Unusable or very error-prone; needs a rescan.
    Poor,
    /// Readable with some errors; a rescan would help.
    Acceptable,
    /// Clean.
    Good,
}

/// A specific reason a page's quality is reduced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QualityIssue {
    /// Mean OCR confidence is low.
    LowConfidence,
    /// Few recognized words are dictionary words (garbled text).
    Garbled,
    /// Much less text than a page of this book normally has.
    LittleText,
    /// No page number could be read.
    NoPageNumber,
    /// The image was blurry.
    Blurry,
    /// Glare covered part of the text.
    Glare,
    /// Part of the page was cut off.
    Clipped,
}

/// Quality assessment of one captured page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageQuality {
    /// Combined score 0-1 (higher is better); used to pick the best shot.
    pub score: f32,
    /// Grade derived from the score and issues.
    pub grade: QualityGrade,
    /// Mean word confidence 0-100.
    pub mean_confidence: f32,
    /// Fraction of alphabetic words found in the dictionary.
    pub dictionary_ratio: f32,
    /// Number of words recognized.
    pub word_count: u32,
    /// Reasons the quality is reduced.
    pub issues: Vec<QualityIssue>,
}

/// Everything read from one page capture: body text, margins and quality.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageReading {
    /// Full OCR output.
    pub ocr: PageOcr,
    /// Indices into `ocr.lines` of body lines (excluding headers/footers/page numbers).
    pub body_lines: Vec<u32>,
    /// Running header text (book or chapter title), if any.
    pub header_text: Option<String>,
    /// Footer text other than the page number, if any.
    pub footer_text: Option<String>,
    /// Page number, if one was read.
    pub printed_number: Option<PrintedPageNumber>,
    /// Quality assessment.
    pub quality: PageQuality,
    /// Areas of the page this shot did not see (hand, fingers), in pixels of `ocr`'s image;
    /// words there were dropped rather than misread.
    #[serde(default)]
    pub occluded: Vec<BBox>,
    /// Version of the processing pipeline (vision + OCR) that produced this
    /// reading; 0 for readings stored before versions existed. Readings from
    /// older pipelines are re-read or outranked by newer shots of the page.
    #[serde(default)]
    pub pipeline_version: u32,
}

impl PageReading {
    /// Body lines in reading order.
    pub fn body(&self) -> impl Iterator<Item = &OcrLine> {
        self.body_lines
            .iter()
            .filter_map(|index| self.ocr.lines.get(*index as usize))
    }

    /// Body text with lines joined by newlines.
    #[must_use]
    pub fn body_text(&self) -> String {
        self.body()
            .map(OcrLine::text)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Result of the fast header/footer pass, used for instant scan feedback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuickReading {
    /// Page number, if one was read.
    pub printed_number: Option<PrintedPageNumber>,
    /// Running header text, if any.
    pub header_text: Option<String>,
    /// Mean confidence of the margin text 0-100.
    pub confidence: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roman_pages_sort_before_arabic() {
        assert!(PageLabel::roman(12) < PageLabel::arabic(1));
        assert!(PageLabel::arabic(2) < PageLabel::arabic(10));
    }

    #[test]
    fn labels_display() {
        assert_eq!(PageLabel::roman(14).to_string(), "xiv");
        assert_eq!(PageLabel::arabic(142).to_string(), "142");
    }
}
