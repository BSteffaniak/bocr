//! Per-line garble detection: text plausibility plus layout geometry.
//!
//! Text plausibility ([`bocr_lexicon::assess_line`]) catches misread words. Some misreads
//! are made of real words, though, and only the geometry shows them:
//!
//! * a hole between two words of a line (glare or a finger hid the words in between);
//! * consecutive words jumping between text rows (a curled page made Tesseract join the
//!   halves of two different lines);
//! * two body lines on the same row (a line split into pieces, or a shard of a curled line);
//! * a vertical gap between consecutive lines that swallowed a line (Tesseract dropped a
//!   blurred or shaded line) where the text runs on mid-sentence: the line after the gap is
//!   flagged. Gaps after a sentence end before a new sentence are taken as section breaks.

// Pixel math: coordinates are far below 2^24.
#![allow(clippy::cast_precision_loss)]

use bocr_lexicon::LineAssessment;
use bocr_ocr_models::{OcrLine, PageOcr, PageReading};

/// A gap between consecutive words wider than this many median word heights is a hole.
pub const HOLE_HEIGHTS: f32 = 1.8;
/// A gap wider than this many median word gaps (and [`HOLE_HEIGHTS`]) is a hole.
pub const HOLE_GAPS: f32 = 4.0;
/// Consecutive words whose vertical centres differ by more than this many median word
/// heights come from different text rows.
pub const JUMP_HEIGHTS: f32 = 0.6;
/// A vertical distance between consecutive body lines of more than this many median line
/// pitches means a line is missing (unless it is a section break).
pub const MISSING_LINE_PITCHES: f32 = 1.6;
/// Two body lines overlapping vertically by at least this fraction of the shorter one share
/// a row.
pub const SAME_ROW_OVERLAP: f32 = 0.5;

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    Some(values[values.len() / 2])
}

fn centre_y(line: &bocr_ocr_models::OcrWord) -> f32 {
    (line.bbox.top + line.bbox.bottom) as f32 / 2.0
}

/// Layout-suspect flag for each of `body` (indices into `ocr.lines`), in order.
#[must_use]
pub fn layout_suspects(ocr: &PageOcr, body: &[u32]) -> Vec<bool> {
    let lines: Vec<&OcrLine> = body
        .iter()
        .filter_map(|index| ocr.lines.get(*index as usize))
        .collect();
    let mut heights: Vec<f32> = lines
        .iter()
        .flat_map(|line| line.words.iter())
        .map(|word| word.bbox.height() as f32)
        .filter(|height| *height > 0.0)
        .collect();
    let mut gaps: Vec<f32> = lines
        .iter()
        .flat_map(|line| line.words.windows(2))
        .map(|pair| (pair[1].bbox.left - pair[0].bbox.right) as f32)
        .filter(|gap| *gap > 0.0)
        .collect();
    let (Some(height), Some(gap)) = (median(&mut heights), median(&mut gaps)) else {
        return vec![false; lines.len()];
    };
    let hole = (height * HOLE_HEIGHTS).max(gap * HOLE_GAPS);
    let jump = height * JUMP_HEIGHTS;
    let mut flags: Vec<bool> = lines
        .iter()
        .map(|line| {
            line.words.windows(2).any(|pair| {
                (pair[1].bbox.left - pair[0].bbox.right) as f32 > hole
                    || (centre_y(&pair[1]) - centre_y(&pair[0])).abs() > jump
            })
        })
        .collect();
    flag_missing_lines(&lines, &mut flags);
    for i in 0..lines.len() {
        for j in i + 1..lines.len() {
            let (a, b) = (&lines[i].bbox, &lines[j].bbox);
            let overlap = a.bottom.min(b.bottom) - a.top.max(b.top);
            let shorter = a.height().min(b.height()).max(1);
            if overlap as f32 >= SAME_ROW_OVERLAP * shorter as f32 {
                flags[i] = true;
                flags[j] = true;
            }
        }
    }
    flags
}

/// Flags the line after each vertical gap that probably swallowed a line.
fn flag_missing_lines(lines: &[&OcrLine], flags: &mut [bool]) {
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by_key(|index| lines[*index].bbox.top);
    let centre = |index: usize| (lines[index].bbox.top + lines[index].bbox.bottom) as f32 / 2.0;
    let mut pitches: Vec<f32> = order
        .windows(2)
        .map(|pair| centre(pair[1]) - centre(pair[0]))
        .filter(|pitch| *pitch > 0.0)
        .collect();
    if pitches.len() < 4 {
        return;
    }
    let Some(pitch) = median(&mut pitches) else {
        return;
    };
    for pair in order.windows(2) {
        let (before, after) = (lines[pair[0]], lines[pair[1]]);
        if centre(pair[1]) - centre(pair[0]) <= pitch * MISSING_LINE_PITCHES {
            continue;
        }
        let ends_sentence = before.words.last().is_some_and(|word| {
            word.text
                .trim_end_matches(['"', '\'', '\u{201d}', '\u{2019}', ')'])
                .ends_with(['.', '!', '?', ':'])
        });
        let short_before = before.words.len() <= 4;
        let starts_sentence = after.words.first().is_some_and(|word| {
            word.text
                .trim_start_matches(['"', '\'', '\u{201c}', '\u{2018}', '('])
                .starts_with(|c: char| c.is_uppercase() || c.is_ascii_digit())
        });
        if !((ends_sentence || short_before) && starts_sentence) {
            flags[pair[1]] = true;
        }
    }
}

/// Plausibility of one OCR line: [`bocr_lexicon::assess_line`] over its words, suspect also
/// when the line's [`OcrLine::layout_suspect`] is set.
#[must_use]
pub fn assess_line(line: &OcrLine) -> LineAssessment {
    let mut assessment = bocr_lexicon::assess_line(
        line.words
            .iter()
            .map(|word| (word.text.as_str(), word.confidence)),
    );
    assessment.suspect |= line.layout_suspect;
    assessment
}

/// Summary of how trustworthy a page's body text is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TextCheck {
    /// Body lines.
    pub lines: u32,
    /// Body lines whose [`assess_line`] is suspect.
    pub suspect_lines: u32,
    /// `suspect_lines / lines` (0 without lines).
    pub suspect_fraction: f32,
}

impl TextCheck {
    /// Checks lines.
    #[must_use]
    pub fn of<'a>(lines: impl IntoIterator<Item = &'a OcrLine>) -> Self {
        let (count, suspect) = lines
            .into_iter()
            .fold((0_u32, 0_u32), |(count, suspect), line| {
                (count + 1, suspect + u32::from(assess_line(line).suspect))
            });
        Self {
            lines: count,
            suspect_lines: suspect,
            suspect_fraction: if count == 0 {
                0.0
            } else {
                suspect as f32 / count as f32
            },
        }
    }

    /// Whether the text is clean enough to stop asking for this page
    /// ([`bocr_lexicon::text_is_clean`]).
    #[must_use]
    pub fn is_clean(&self) -> bool {
        bocr_lexicon::text_is_clean(self.lines, self.suspect_lines)
    }
}

/// [`TextCheck`] of a reading's body lines.
#[must_use]
pub fn check_text(reading: &PageReading) -> TextCheck {
    TextCheck::of(reading.body())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::*;

    fn all(ocr: &PageOcr) -> Vec<u32> {
        (0..u32::try_from(ocr.lines.len()).unwrap()).collect()
    }

    #[test]
    fn regular_page_has_no_layout_suspects() {
        let ocr = page(body(20, BODY_TOP, 92.0));
        assert!(layout_suspects(&ocr, &all(&ocr)).iter().all(|flag| !flag));
    }

    #[test]
    fn holes_jumps_and_shared_rows_are_suspect() {
        let mut lines = body(10, BODY_TOP, 92.0);
        // A hole: shift the second half of line 2 far right.
        let half = lines[2].words.len() / 2;
        for word in &mut lines[2].words[half..] {
            word.bbox.left += 400;
            word.bbox.right += 400;
        }
        // A jump: the second half of line 5 sits a row lower.
        for word in &mut lines[5].words[half..] {
            word.bbox.top += PITCH;
            word.bbox.bottom += PITCH;
        }
        // A missing line mid-sentence after line 6 (fixture lines run on).
        for line in &mut lines[7..] {
            line.bbox.top += PITCH;
            line.bbox.bottom += PITCH;
            for word in &mut line.words {
                word.bbox.top += PITCH;
                word.bbox.bottom += PITCH;
            }
        }
        // A shard on line 8's row.
        let shard = text_line(&["ape"], RIGHT + 20, BODY_TOP + 9 * PITCH, 90.0);
        lines.push(shard);
        let ocr = page(lines);
        let flags = layout_suspects(&ocr, &all(&ocr));
        let flagged: Vec<usize> = (0..flags.len()).filter(|i| flags[*i]).collect();
        assert_eq!(flagged, vec![2, 5, 7, 8, 10]);
    }

    #[test]
    fn section_breaks_are_not_missing_lines() {
        let mut lines = body(10, BODY_TOP, 92.0);
        let last = lines[4].words.len() - 1;
        lines[4].words[last].text = "end.".to_string();
        lines[5].words[0].text = "Later".to_string();
        for line in &mut lines[5..] {
            line.bbox.top += PITCH;
            line.bbox.bottom += PITCH;
        }
        let ocr = page(lines);
        assert!(layout_suspects(&ocr, &all(&ocr)).iter().all(|flag| !flag));
    }

    #[test]
    fn text_check_counts_suspect_lines() {
        let mut lines = body(20, BODY_TOP, 92.0);
        lines[3] = text_line(
            &["tl1e", "rnorning", "~", "wo~rd"],
            LEFT,
            BODY_TOP + 3 * PITCH,
            60.0,
        );
        let check = TextCheck::of(&lines[..10]);
        assert_eq!((check.lines, check.suspect_lines), (10, 1));
        assert!(!check.is_clean());
        assert!(TextCheck::of(&lines[4..]).is_clean());
        assert!(!TextCheck::of(&[]).is_clean());
    }
}
