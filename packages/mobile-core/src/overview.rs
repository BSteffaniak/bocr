//! Derived book state: ordering, coverage, review data, page details.
//!
//! Everything here is recomputed from a [`BookSnapshot`]; nothing is stored.

use std::collections::BTreeMap;

use bocr_library_models::{BookSnapshot, StoredObservation};
use bocr_ocr_models::{NumeralStyle, OcrLine, PageLabel, QualityGrade, QualityIssue};
use bocr_ordering_models::{
    Issue, MissingKind, Observation, ObservationId, OrderedBook, PageCoverage, PageKey, PageRegion,
    PageSlot, Slot, SpreadSide,
};
use bocr_vision_models::PageSide;

/// State of one coverage-bar cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoverageState {
    /// Captured with this grade.
    Captured(QualityGrade),
    /// Not captured.
    Missing,
    /// Acknowledged absent.
    Acknowledged,
}

/// One coverage-bar cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverageCell {
    /// Label or `"?"`.
    pub label: String,
    /// State.
    pub state: CoverageState,
    /// Page key when captured.
    pub page_key: Option<PageKey>,
}

/// Coverage of a book.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    /// Cells in order.
    pub cells: Vec<CoverageCell>,
    /// Pages captured.
    pub captured: u32,
    /// Unacknowledged missing pages.
    pub missing: u32,
    /// Fix-list length.
    pub issues: u32,
}

/// Solved state of a book plus lookup tables.
#[derive(Clone, Debug)]
pub struct Derived {
    /// Solver output.
    pub ordered: OrderedBook,
    /// Stored observations by id.
    pub observations: BTreeMap<ObservationId, StoredObservation>,
    /// Latest user text edit per page.
    pub edits: BTreeMap<PageKey, String>,
    /// The solver's input (observations with a finished reading), for per-page
    /// coverage.
    pub inputs: Vec<Observation>,
}

const fn spread_side(side: PageSide) -> SpreadSide {
    match side {
        PageSide::Single => SpreadSide::Single,
        PageSide::Left => SpreadSide::Left,
        PageSide::Right => SpreadSide::Right,
    }
}

/// Converts a stored observation with a finished reading to solver input.
#[must_use]
pub fn to_observation(stored: &StoredObservation) -> Option<Observation> {
    let reading = stored.reading.as_ref()?;
    Some(Observation {
        id: stored.id,
        seq: stored.seq,
        session_id: stored.session_id,
        still_id: stored.still_id,
        side: spread_side(stored.side),
        // Two independent reads: the full pass, else the fast margin pass
        // (which reads the margins on their own and sometimes catches a
        // single-digit number the full layout analysis drops).
        printed_number: reading.printed_number.clone().or_else(|| {
            stored
                .quick
                .as_ref()
                .and_then(|quick| quick.printed_number.clone())
        }),
        header_text: reading.header_text.clone(),
        body: reading.body().cloned().collect::<Vec<OcrLine>>(),
        quality_score: reading.quality.score,
        grade: reading.quality.grade,
        occluded: reading.occluded.clone(),
        page_size: (reading.ocr.width, reading.ocr.height),
        pipeline_version: reading.pipeline_version,
    })
}

/// Solves a snapshot.
#[must_use]
pub fn derive(snapshot: BookSnapshot) -> Derived {
    let inputs: Vec<Observation> = snapshot
        .observations
        .iter()
        .filter_map(to_observation)
        .collect();
    let ordered = bocr_ordering::solve(&inputs, &snapshot.overrides);
    let mut edits = BTreeMap::new();
    for edit in &snapshot.edits {
        if let Some(page) = ordered.page_of(edit.target) {
            edits.insert(page.key, edit.text.clone());
        }
    }
    let observations = snapshot
        .observations
        .into_iter()
        .map(|observation| (observation.id, observation))
        .collect();
    Derived {
        ordered,
        observations,
        edits,
        inputs,
    }
}

/// Coverage bar for a solved book.
#[must_use]
pub fn coverage(ordered: &OrderedBook) -> Coverage {
    let mut coverage = Coverage {
        // Shots set aside as unreadable (no page could take them) count as
        // something to fix: retake those pages or delete the shots.
        issues: u32::try_from(ordered.issues.len() + ordered.unplaced.len()).unwrap_or(u32::MAX),
        ..Coverage::default()
    };
    for slot in &ordered.slots {
        match slot {
            Slot::Page(page) => {
                coverage.captured += 1;
                coverage.cells.push(CoverageCell {
                    label: page
                        .label
                        .map_or_else(|| "?".to_string(), |label| label.to_string()),
                    state: CoverageState::Captured(page.grade),
                    page_key: Some(page.key),
                });
            }
            Slot::Missing {
                label,
                acknowledged,
                ..
            } => {
                if !acknowledged {
                    coverage.missing += 1;
                }
                coverage.cells.push(CoverageCell {
                    label: label.to_string(),
                    state: if *acknowledged {
                        CoverageState::Acknowledged
                    } else {
                        CoverageState::Missing
                    },
                    page_key: None,
                });
            }
        }
    }
    coverage
}

/// Parses a user-entered page label: digits (Arabic) or Roman numerals.
///
/// # Errors
///
/// * the text is neither a positive integer nor valid Roman numerals
pub fn parse_label(text: &str) -> Result<PageLabel, String> {
    let trimmed = text.trim().trim_start_matches(['p', 'P', '.', ' ']);
    if let Ok(value) = trimmed.parse::<u32>()
        && value > 0
    {
        return Ok(PageLabel::arabic(value));
    }
    let lower = trimmed.to_lowercase();
    if !lower.is_empty() && lower.chars().all(|c| "ivxlcdm".contains(c)) {
        let value = roman_value(&lower);
        if value > 0 && bocr_ocr_models::to_roman(value) == lower {
            return Ok(PageLabel::roman(value));
        }
    }
    Err(format!("'{text}' is not a page number"))
}

fn roman_value(text: &str) -> u32 {
    let digit = |c| match c {
        'i' => 1,
        'v' => 5,
        'x' => 10,
        'l' => 50,
        'c' => 100,
        'd' => 500,
        'm' => 1000,
        _ => 0,
    };
    let values: Vec<u32> = text.chars().map(digit).collect();
    let mut total = 0u32;
    for (index, value) in values.iter().enumerate() {
        if values.get(index + 1).is_some_and(|next| next > value) {
            total = total.saturating_sub(*value);
        } else {
            total += value;
        }
    }
    total
}

/// Human-readable label text.
#[must_use]
pub fn label_text(label: Option<PageLabel>) -> Option<String> {
    label.map(|label| label.to_string())
}

/// Human description of an issue.
#[must_use]
pub fn issue_message(issue: &Issue, ordered: &OrderedBook) -> String {
    let page_name = |key: PageKey| {
        ordered
            .pages()
            .find(|page| page.key == key)
            .and_then(|page| page.label)
            .map_or_else(
                || "An unnumbered page".to_string(),
                |label| format!("Page {label}"),
            )
    };
    match issue {
        Issue::Missing { label, kind } => match kind {
            MissingKind::LikelyText => format!("Page {label} is missing"),
            MissingKind::LikelyBlank => {
                format!("Page {label} is missing (probably blank or an illustration)")
            }
            MissingKind::Unknown => format!("Page {label} was not captured"),
        },
        Issue::LowQuality { key, grade } => match grade {
            QualityGrade::Poor => format!("{} is hard to read — rescan it", page_name(*key)),
            _ => format!("{} could be clearer", page_name(*key)),
        },
        Issue::UncertainOrder { key, .. } => {
            format!("{}: position is a guess — check it", page_name(*key))
        }
        Issue::DuplicateLabel { label, keys } => {
            format!("{} different pages are numbered {label}", keys.len())
        }
        Issue::OverrideConflict { overrides } => {
            format!(
                "{} of your corrections contradict each other",
                overrides.len()
            )
        }
    }
}

/// Human description of a quality issue.
#[must_use]
pub const fn quality_note(issue: QualityIssue) -> &'static str {
    match issue {
        QualityIssue::LowConfidence => "Low recognition confidence",
        QualityIssue::Garbled => "Some lines could not be read reliably",
        QualityIssue::LittleText => "Less text than expected",
        QualityIssue::NoPageNumber => "No page number found",
        QualityIssue::Blurry => "The image was blurry",
        QualityIssue::Glare => "Glare covered part of the text",
        QualityIssue::Clipped => "Part of the page was cut off",
    }
}

/// Completeness at or above which a page counts as fully captured.
pub const COMPLETE_PAGE: f32 = bocr_ordering::COMPLETE_ENOUGH;

/// Estimated share (0-1) of a page's text captured by all its shots so far
/// (see [`bocr_ordering::completeness`]); `None` while the book has too few
/// pages to know what a full page holds.
#[must_use]
pub fn page_completeness(derived: &Derived, page: &PageSlot) -> Option<f32> {
    bocr_ordering::completeness(&derived.ordered)
        .get(&page.key)
        .map(|estimate| estimate.fraction)
}

/// What all shots of a page have read of it (see
/// [`bocr_ordering::page_coverage`]): whether it is done, and where it is
/// still unread in its latest shot.
#[must_use]
pub fn page_coverage(derived: &Derived, page: &PageSlot) -> PageCoverage {
    let completeness = bocr_ordering::completeness(&derived.ordered);
    bocr_ordering::page_coverage(page, &derived.inputs, completeness.get(&page.key))
}

/// Whether the scan screen calls a page done, and its estimated completeness.
///
/// Done means every line of the page was read cleanly in some shot (none still
/// unclear, cut by a hand or the frame, or hidden) and the page is complete
/// when that can be estimated. The grade is not used: it belongs to the best
/// single shot, while several imperfect shots can fuse into clean text.
#[must_use]
pub fn page_done(derived: &Derived, page: &PageSlot) -> (bool, Option<f32>) {
    (
        page_coverage(derived, page).done,
        page_completeness(derived, page),
    )
}

/// Where on the page its unread part is, in words for the guidance line
/// ("left side", "bottom"); the two largest areas.
#[must_use]
pub fn where_missing_text(regions: &[PageRegion]) -> Option<String> {
    let words: Vec<&str> = regions
        .iter()
        .take(2)
        .map(|region| match region {
            PageRegion::Left => "left side",
            PageRegion::Right => "right side",
            PageRegion::Top => "top",
            PageRegion::Bottom => "bottom",
            PageRegion::Middle => "middle",
        })
        .collect();
    (!words.is_empty()).then(|| words.join(" and "))
}

/// The page's display text: the user's edit or the fused OCR text.
#[must_use]
pub fn page_text(derived: &Derived, page: &PageSlot) -> (String, bool) {
    derived.edits.get(&page.key).map_or_else(
        || (bocr_text::page_text(page), false),
        |edit| (edit.clone(), true),
    )
}

/// Image path of a page's best shot (falls back to any member with an image).
#[must_use]
pub fn page_image(derived: &Derived, page: &PageSlot) -> Option<String> {
    std::iter::once(&page.best)
        .chain(&page.members)
        .filter_map(|id| derived.observations.get(id))
        .find_map(|observation| observation.image_path.clone())
}

/// Observations of a page ranked best-first (quality score, then id).
#[must_use]
pub fn ranked_shots(derived: &Derived, page: &PageSlot) -> Vec<ObservationId> {
    let score = |id: &ObservationId| {
        derived
            .observations
            .get(id)
            .and_then(|observation| observation.reading.as_ref())
            .map_or(0.0, |reading| reading.quality.score)
    };
    let mut members = page.members.clone();
    members.sort_by(|a, b| {
        (b == &page.best)
            .cmp(&(a == &page.best))
            .then(score(b).total_cmp(&score(a)))
            .then(a.cmp(b))
    });
    members
}

/// Whether a label is an Arabic number (for parity-aware UI).
#[must_use]
pub fn is_arabic(label: PageLabel) -> bool {
    label.style == NumeralStyle::Arabic
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_labels() {
        assert_eq!(parse_label("57"), Ok(PageLabel::arabic(57)));
        assert_eq!(parse_label("p. 12"), Ok(PageLabel::arabic(12)));
        assert_eq!(parse_label("xiv"), Ok(PageLabel::roman(14)));
        assert_eq!(parse_label("XIV"), Ok(PageLabel::roman(14)));
        assert!(parse_label("iiii").is_err());
        assert!(parse_label("0").is_err());
        assert!(parse_label("abc").is_err());
    }

    #[test]
    fn coverage_counts_missing_and_acknowledged() {
        let ordered = OrderedBook {
            slots: vec![
                Slot::Missing {
                    label: PageLabel::arabic(1),
                    kind: MissingKind::LikelyText,
                    acknowledged: false,
                },
                Slot::Missing {
                    label: PageLabel::arabic(2),
                    kind: MissingKind::LikelyBlank,
                    acknowledged: true,
                },
            ],
            issues: Vec::new(),
            unplaced: Vec::new(),
        };
        let coverage = coverage(&ordered);
        assert_eq!(coverage.missing, 1);
        assert_eq!(coverage.cells[1].state, CoverageState::Acknowledged);
    }
}
