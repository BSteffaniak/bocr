//! Per-page completeness: how much of each page's text the captures cover.

use std::collections::BTreeMap;

use bocr_ordering_models::{MissingKind, OrderedBook, PageKey, PageSlot, Slot};

use crate::text::ratio;

/// Fewest pages with text needed to estimate a book's typical page; with
/// fewer, [`completeness`] returns no estimates.
pub const COMPLETENESS_MIN_PAGES: usize = 5;

/// A page whose suspect lines are at most `1 /` this of its lines reads
/// well enough to estimate the book's typical page from.
const READABLE_SUSPECT_SHARE: usize = 5;

/// Fewest readable pages to estimate the typical page from them alone
/// (otherwise every page with text is used).
const COMPLETENESS_MIN_SAMPLE: usize = 3;

/// Pages (not chapter openers) from which the typical page is their line
/// counts' 75th percentile rather than their median.
const FULL_PAGE_QUANTILE_PAGES: usize = 8;

/// Share of a typical page's lines a chapter opener has (openers start
/// lower on the page).
pub const OPENER_SHARE: f32 = 0.5;

/// Estimates at or above this are reported as 1 (OCR and layout jitter).
pub const COMPLETE_ENOUGH: f32 = 0.9;

/// Estimated coverage of one page's text by its captures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Completeness {
    /// The page.
    pub key: PageKey,
    /// Estimated fraction of the page's text captured, 0-1:
    /// `vertical * horizontal`. E.g. 0.6 for a page captured only down to
    /// 60% of its height. Values ≥ [`COMPLETE_ENOUGH`] are reported as 1.
    pub fraction: f32,
    /// Fused lines relative to the book's typical full page (75th percentile
    /// of line counts, the median with fewer than 8 pages; from the pages
    /// that read well — at most a fifth of their lines suspect — when there
    /// are at least three), 0-1. Legitimately short pages count as complete: a
    /// chapter opener (starts with a short heading line) is compared with
    /// [`OPENER_SHARE`] of a page, and a chapter's last page (its last line
    /// ends a sentence and the next page starts with a heading or nothing
    /// follows, or it ends a paragraph and a likely blank gap follows) is 1.
    pub vertical: f32,
    /// The page's typical line length (75th percentile of fused line lengths,
    /// so paragraph ends do not count) relative to the book's typical line
    /// length (median over pages), 0-1. Low when every line was cut at the
    /// left or right page edge.
    pub horizontal: f32,
}

/// Number of characters of a line.
fn chars(text: &str) -> usize {
    text.chars().count()
}

/// The `q`-quantile (0-1) of sorted `values` (nearest rank).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)] // Indices of small vectors.
fn quantile(sorted: &[usize], q: f32) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let index = ((sorted.len() - 1) as f32 * q).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

/// 75th percentile of a page's line lengths in characters.
fn typical_line(page: &PageSlot) -> usize {
    let mut lengths: Vec<usize> = page.lines.iter().map(|line| chars(&line.text)).collect();
    lengths.sort_unstable();
    quantile(&lengths, 0.75)
}

/// Whether `text` reads like a heading: at most four words, shorter than
/// half a typical line, not ending a clause or sentence.
fn is_heading(text: &str, line_length: usize) -> bool {
    let trimmed = text.trim();
    !trimmed.is_empty()
        && trimmed.split_whitespace().count() <= 4
        && chars(trimmed) * 2 < line_length
        && !trimmed.ends_with(['.', ',', ';', ':', '-'])
}

/// Whether `text` ends a sentence and (being shorter than a typical line) a
/// paragraph.
fn ends_paragraph(text: &str, line_length: usize) -> bool {
    let trimmed = text.trim_end_matches(['"', '\'', '”', '’', ')']);
    trimmed.ends_with(['.', '!', '?']) && chars(text) * 100 < line_length * 85
}

/// Estimates how completely each captured page's text was captured, from
/// the solved book alone (see [`Completeness`] for the measures).
///
/// A page whose top and bottom were seen
/// ([`PageSlot::top_seen`](bocr_ordering_models::PageSlot::top_seen),
/// `bottom_seen`) and whose text is clean ([`page_text_clean`]) is
/// vertically complete whatever its line count.
///
/// Use it to tell the user "p. 57: about 60% captured, show the rest".
/// Pages without any text (blank or illustration captures) have no entry,
/// and neither has any page when the book has fewer than
/// [`COMPLETENESS_MIN_PAGES`] pages with text (no typical page to compare
/// with): absent means unknown.
#[must_use]
pub fn completeness(book: &OrderedBook) -> BTreeMap<PageKey, Completeness> {
    let pages: Vec<&PageSlot> = book.pages().filter(|page| !page.lines.is_empty()).collect();
    if pages.len() < COMPLETENESS_MIN_PAGES {
        return BTreeMap::new();
    }
    // The typical page comes from pages whose text reads well: a garbled
    // shot (curl, hand) splits lines and adds junk ones, inflating counts.
    let readable: Vec<&PageSlot> = pages
        .iter()
        .copied()
        .filter(|page| {
            usize::try_from(page.suspect_lines).unwrap_or(usize::MAX) * READABLE_SUSPECT_SHARE
                <= page.lines.len()
        })
        .collect();
    let sample: &[&PageSlot] = if readable.len() >= COMPLETENESS_MIN_SAMPLE {
        &readable
    } else {
        &pages
    };
    let mut page_lines: Vec<usize> = sample.iter().map(|page| typical_line(page)).collect();
    page_lines.sort_unstable();
    let line_length = quantile(&page_lines, 0.5).max(1);
    let mut counts: Vec<usize> = sample
        .iter()
        .filter(|page| !is_heading(&page.lines[0].text, line_length))
        .map(|page| page.lines.len())
        .collect();
    counts.sort_unstable();
    // With few pages one overfull page (lines split by OCR) would set the
    // 75th percentile: use the median until there are enough.
    let q = if counts.len() >= FULL_PAGE_QUANTILE_PAGES {
        0.75
    } else {
        0.5
    };
    let full = quantile(&counts, q).max(1);

    // What follows each page in reading order: the next page's first line,
    // or whether a likely blank gap (or nothing) follows.
    let mut out = BTreeMap::new();
    for (index, slot) in book.slots.iter().enumerate() {
        let Slot::Page(page) = slot else { continue };
        let (Some(first), Some(last)) = (page.lines.first(), page.lines.last()) else {
            continue;
        };
        let opener = is_heading(&first.text, line_length);
        // A chapter's (or the book's) last page: it ends a sentence and the
        // next page opens a chapter (or there is none), or it ends a
        // paragraph and a likely blank page follows.
        let ends_sentence = last
            .text
            .trim_end_matches(['"', '\'', '”', '’', ')'])
            .ends_with(['.', '!', '?']);
        let chapter_end = ends_sentence
            && match book.slots.get(index + 1) {
                Some(Slot::Page(next)) => next
                    .lines
                    .first()
                    .is_some_and(|line| is_heading(&line.text, line_length)),
                Some(Slot::Missing { kind, .. }) => {
                    *kind == MissingKind::LikelyBlank && ends_paragraph(&last.text, line_length)
                }
                None => true,
            };
        let expected = if opener {
            OPENER_SHARE * ratio(full, 1)
        } else {
            ratio(full, 1)
        };
        // Its top and bottom were seen and every line between reads well:
        // nothing is missing, however few lines it has.
        let vertical =
            if chapter_end || (page.top_seen && page.bottom_seen && page_text_clean(page)) {
                1.0
            } else {
                snap(ratio(page.lines.len(), 1) / expected)
            };
        let horizontal = snap(ratio(typical_line(page), line_length));
        out.insert(
            page.key,
            Completeness {
                key: page.key,
                fraction: snap(vertical * horizontal),
                vertical,
                horizontal,
            },
        );
    }
    out
}

/// Whether a page's fused text (all its shots so far) is good enough to stop
/// asking for the page.
///
/// It is when it has lines, none of them still
/// [`cut`](bocr_ordering_models::FusedLine::cut_start) at either end (a
/// hand or the frame edge hid part of it in every shot), and at most
/// [`bocr_lexicon::MAX_SUSPECT_LINES_DONE`] of them (and at most
/// [`bocr_lexicon::DONE_SUSPECT_FRACTION`]) are still
/// [`suspect`](bocr_ordering_models::FusedLine::suspect) after fusion.
///
/// This judges the text only. A page is done when this holds and its
/// [`completeness`] (when known) is at least [`COMPLETE_ENOUGH`], and no
/// text is hidden in every shot: [`crate::page_coverage`] combines all three
/// (its `done`). Otherwise the scan screen should ask to show the page again
/// (another shot lets fusion replace the suspect lines and fill the cut
/// ones).
#[must_use]
pub fn page_text_clean(page: &PageSlot) -> bool {
    bocr_lexicon::text_is_clean(
        u32::try_from(page.lines.len()).unwrap_or(u32::MAX),
        page.suspect_lines,
    ) && page
        .lines
        .iter()
        .all(|line| !line.cut_start && !line.cut_end)
}

/// Clamps to 0-1, reporting values ≥ [`COMPLETE_ENOUGH`] as 1.
fn snap(value: f32) -> f32 {
    if value >= COMPLETE_ENOUGH {
        1.0
    } else {
        value.clamp(0.0, 1.0)
    }
}
