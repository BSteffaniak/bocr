//! Page quality grading from OCR output and capture metrics.

use bocr_ocr_models::{BBox, OcrLine, OcrWord, PageOcr, PageQuality, QualityGrade, QualityIssue};
use bocr_vision_models::FrameMetrics;

/// Scores at or above this are [`QualityGrade::Good`].
pub const GOOD_SCORE: f32 = 0.75;
/// Scores at or above this (and below [`GOOD_SCORE`]) are [`QualityGrade::Acceptable`].
pub const ACCEPTABLE_SCORE: f32 = 0.5;

/// Mean word confidence below this raises [`QualityIssue::LowConfidence`] (caps at Acceptable).
pub const LOW_CONFIDENCE: f32 = 70.0;
/// Mean word confidence below this makes the page Poor regardless of the score.
pub const UNUSABLE_CONFIDENCE: f32 = 50.0;
/// Confidence mapped to a zero / full confidence component.
const CONFIDENCE_FLOOR: f32 = 50.0;
const CONFIDENCE_FULL: f32 = 90.0;

/// Dictionary ratio below this raises [`QualityIssue::Garbled`] (caps at Acceptable).
pub const GARBLED_RATIO: f32 = 0.75;
/// Dictionary ratio mapped to a zero / full dictionary component.
const DICTIONARY_FLOOR: f32 = 0.5;
const DICTIONARY_FULL: f32 = 0.92;
/// Tokens shorter than this (after trimming punctuation) are not dictionary-checked.
pub const MIN_CHECKED_LEN: usize = 3;
/// Fewer checkable words than this make the dictionary ratio unreliable (no Garbled issue).
const MIN_CHECKED_WORDS: usize = 10;

/// More than this fraction of suspect body lines raises [`QualityIssue::Garbled`].
///
/// Suspect lines are judged by [`crate::assess_line`]; the issue caps the grade at
/// Acceptable even when the page as a whole reads well: garble is often local (a curled
/// corner, glare on a few lines).
pub const SUSPECT_LINES_GARBLED: f32 = 0.08;
/// More than this fraction of suspect body lines makes the page Poor.
pub const SUSPECT_LINES_POOR: f32 = 0.3;
/// Fewest body lines for the suspect-line fraction to count.
const MIN_ASSESSED_LINES: u32 = 3;
/// Score lost per unit of suspect-line fraction.
const PENALTY_SUSPECT_LINES: f32 = 0.6;

/// Body word count below this raises [`QualityIssue::LittleText`] unless the page plausibly
/// ends a chapter (a novel page has ~250-400 words).
pub const LITTLE_TEXT_WORDS: u32 = 40;
/// Body word count that earns the full text-amount component.
const FULL_TEXT_WORDS: u32 = 150;

/// Analysis-frame Laplacian variance below this raises [`QualityIssue::Blurry`]
/// (`0` means "not measured").
pub const BLURRY_SHARPNESS: f32 = 60.0;
/// Glare fraction above this raises [`QualityIssue::Glare`].
pub const GLARE_FRACTION: f32 = 0.02;

const WEIGHT_CONFIDENCE: f32 = 0.45;
const WEIGHT_DICTIONARY: f32 = 0.35;
const WEIGHT_TEXT: f32 = 0.20;
const PENALTY_BLURRY: f32 = 0.10;
const PENALTY_GLARE: f32 = 0.08;
const PENALTY_CLIPPED: f32 = 0.10;
const PENALTY_NO_NUMBER: f32 = 0.05;
/// Body lines cut by the image's side edges (at least this many, and at least
/// [`CUT_LINES_FRACTION`] of them) make a shot partial.
const MIN_CUT_LINES: usize = 3;
const CUT_LINES_FRACTION: f32 = 0.2;
/// Smallest visible fraction of the text area credited when scaling the expected amount of
/// text of a partly occluded page.
const MIN_VISIBLE: f32 = 0.2;

fn ramp(value: f32, floor: f32, full: f32) -> f32 {
    ((value - floor) / (full - floor)).clamp(0.0, 1.0)
}

#[allow(clippy::cast_precision_loss)] // counts are small
fn ratio(part: usize, whole: usize) -> f32 {
    if whole == 0 {
        0.0
    } else {
        part as f32 / whole as f32
    }
}

/// Whether a short page plausibly ends a chapter (or is a short chapter opener): clean text
/// that ends a sentence, sitting in the upper part of the page or starting low on it.
fn plausible_short_page(
    ocr: &PageOcr,
    body: &[&bocr_ocr_models::OcrLine],
    confidence: f32,
    dictionary: f32,
) -> bool {
    let (Some(first), Some(last)) = (body.first(), body.last()) else {
        return false;
    };
    let ends_sentence = last
        .words
        .last()
        .is_some_and(|word| word.text.ends_with(['.', '!', '?', '"', '”', '\'', '’']));
    #[allow(clippy::cast_precision_loss)] // pixel coordinates
    let (top, bottom, height) = (
        first.bbox.top as f32,
        last.bbox.bottom as f32,
        ocr.height.max(1) as f32,
    );
    ends_sentence
        && confidence >= LOW_CONFIDENCE
        && dictionary >= GARBLED_RATIO
        && (bottom < height * 0.6 || top > height * 0.3)
}

/// Number of dictionary-checkable words (alphabetic, at least [`MIN_CHECKED_LEN`] letters)
/// and how many of them are English words.
fn dictionary_counts(words: &[&OcrWord]) -> (usize, usize) {
    words
        .iter()
        .map(|word| word.text.as_str())
        .filter(|text| {
            bocr_lexicon::is_alphabetic(text)
                && text
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .chars()
                    .count()
                    >= MIN_CHECKED_LEN
        })
        .fold((0, 0), |(checked, known), text| {
            (
                checked + 1,
                known + usize::from(bocr_lexicon::is_word(text)),
            )
        })
}

/// Appends capture-metric issues and returns their score penalty.
fn metric_issues(metrics: &FrameMetrics, issues: &mut Vec<QualityIssue>) -> f32 {
    let mut penalty = 0.0;
    if metrics.sharpness > 0.0 && metrics.sharpness < BLURRY_SHARPNESS {
        issues.push(QualityIssue::Blurry);
        penalty += PENALTY_BLURRY;
    }
    if metrics.glare_fraction > GLARE_FRACTION {
        issues.push(QualityIssue::Glare);
        penalty += PENALTY_GLARE;
    }
    if metrics.clipped {
        issues.push(QualityIssue::Clipped);
        penalty += PENALTY_CLIPPED;
    }
    penalty
}

/// Fraction of the text area (body lines plus occluders, clipped to the page) not hidden by
/// `occluded`, and whether any occluder covers part of it.
#[allow(clippy::cast_precision_loss)] // pixel areas of a page are far below 2^24 squared
fn visible_fraction(ocr: &PageOcr, body: &[&OcrLine], occluded: &[BBox]) -> (f32, bool) {
    let Some(first) = body.first() else {
        return (1.0, false);
    };
    let text = body
        .iter()
        .skip(1)
        .fold(first.bbox, |acc, line| acc.union(&line.bbox));
    let page = BBox {
        left: 0,
        top: 0,
        right: i32::try_from(ocr.width).unwrap_or(i32::MAX),
        bottom: i32::try_from(ocr.height).unwrap_or(i32::MAX),
    };
    let clip = |a: &BBox, b: &BBox| BBox {
        left: a.left.max(b.left),
        top: a.top.max(b.top),
        right: a.right.min(b.right),
        bottom: a.bottom.min(b.bottom),
    };
    let area = |b: &BBox| (b.width().max(0) as f32) * (b.height().max(0) as f32);
    let region = occluded.iter().fold(text, |acc, bbox| {
        let inside = clip(bbox, &page);
        if area(&inside) > 0.0 {
            acc.union(&inside)
        } else {
            acc
        }
    });
    let hidden: f32 = occluded.iter().map(|bbox| area(&clip(bbox, &region))).sum();
    let total = area(&region).max(1.0);
    let touches = occluded.iter().any(|bbox| area(&clip(bbox, &text)) > 0.0);
    ((1.0 - hidden / total).clamp(MIN_VISIBLE, 1.0), touches)
}

/// Whether enough body lines are cut by the image's side edges to call the shot partial.
fn edge_cut(body: &[&OcrLine]) -> bool {
    let cut_lines = body
        .iter()
        .filter(|line| line.cut_start || line.cut_end)
        .count();
    #[allow(clippy::cast_precision_loss)] // line counts are small
    let enough = cut_lines as f32 >= CUT_LINES_FRACTION * body.len() as f32;
    cut_lines >= MIN_CUT_LINES && enough
}

/// Grades a page from its OCR output, body lines (indices into `ocr.lines`), whether a page
/// number was found, and the capture metrics.
///
/// `score = 0.45 * confidence + 0.35 * dictionary + 0.20 * text_amount - penalties`, where
/// the components ramp linearly: mean word confidence 50 -> 90, dictionary ratio
/// 0.5 -> 0.92, body words 0 -> 150 (full if a short page plausibly ends a chapter).
/// Penalties: blurry 0.10, glare 0.08, clipped 0.10, no page number 0.05, and 0.6 times the
/// fraction of suspect body lines ([`crate::assess_line`], counted from 3 lines on).
/// Grade: [`GOOD_SCORE`] / [`ACCEPTABLE_SCORE`] thresholds; `LowConfidence`, `Garbled`
/// (dictionary ratio below [`GARBLED_RATIO`] or more than [`SUSPECT_LINES_GARBLED`] suspect
/// lines), `LittleText` and `Clipped` cap the grade at Acceptable; a page without words,
/// with mean confidence below [`UNUSABLE_CONFIDENCE`] or more than [`SUSPECT_LINES_POOR`]
/// suspect lines is Poor. A missing page number only costs a
/// little score.
#[must_use]
pub fn grade(
    ocr: &PageOcr,
    body_lines: &[u32],
    has_number: bool,
    metrics: &FrameMetrics,
) -> PageQuality {
    grade_with(ocr, body_lines, has_number, metrics, &[])
}

/// [`grade`] for a shot partly hidden by `occluded` (hand, fingers; page pixels).
///
/// Hidden words are missing, not garbled: the amount of text expected (for
/// [`QualityIssue::LittleText`] and the text component) shrinks with the visible fraction
/// of the text area. A shot that does not show all of its text (an occluder over the text
/// area, or at least 3 and 20% of the body lines cut by the image's side edges) gets
/// [`QualityIssue::Clipped`] (caps the grade at Acceptable, costs 0.10 once).
#[must_use]
pub fn grade_with(
    ocr: &PageOcr,
    body_lines: &[u32],
    has_number: bool,
    metrics: &FrameMetrics,
    occluded: &[BBox],
) -> PageQuality {
    let body: Vec<&bocr_ocr_models::OcrLine> = body_lines
        .iter()
        .filter_map(|index| ocr.lines.get(*index as usize))
        .collect();
    let words: Vec<&OcrWord> = body.iter().flat_map(|line| line.words.iter()).collect();
    let word_count = u32::try_from(words.len()).unwrap_or(u32::MAX);

    #[allow(clippy::cast_precision_loss)] // word counts are small
    let mean_confidence = if words.is_empty() {
        ocr.mean_confidence
    } else {
        words.iter().map(|word| word.confidence).sum::<f32>() / words.len() as f32
    };

    let (checked, known) = dictionary_counts(&words);
    let dictionary_ratio = ratio(known, checked);

    let check = crate::assess::TextCheck::of(body.iter().copied());
    let suspect_lines = if check.lines >= MIN_ASSESSED_LINES {
        check.suspect_fraction
    } else {
        0.0
    };

    let mut issues = Vec::new();
    if mean_confidence < LOW_CONFIDENCE {
        issues.push(QualityIssue::LowConfidence);
    }
    if (checked >= MIN_CHECKED_WORDS && dictionary_ratio < GARBLED_RATIO)
        || suspect_lines > SUSPECT_LINES_GARBLED
    {
        issues.push(QualityIssue::Garbled);
    }
    let (visible, occluded_text) = visible_fraction(ocr, &body, occluded);
    let short_ok =
        word_count > 0 && plausible_short_page(ocr, &body, mean_confidence, dictionary_ratio);
    #[allow(clippy::cast_precision_loss)] // word counts are small
    let (full_words, little_words) = (
        FULL_TEXT_WORDS as f32 * visible,
        LITTLE_TEXT_WORDS as f32 * visible,
    );
    #[allow(clippy::cast_precision_loss)] // word counts are small
    let text_component = if short_ok {
        1.0
    } else {
        (word_count as f32 / full_words).min(1.0)
    };
    #[allow(clippy::cast_precision_loss)] // word counts are small
    if (word_count as f32) < little_words && !short_ok {
        issues.push(QualityIssue::LittleText);
    }
    let mut penalty = PENALTY_SUSPECT_LINES * suspect_lines;
    if !has_number {
        issues.push(QualityIssue::NoPageNumber);
        penalty += PENALTY_NO_NUMBER;
    }
    penalty += metric_issues(metrics, &mut issues);
    if (occluded_text || edge_cut(&body)) && !issues.contains(&QualityIssue::Clipped) {
        issues.push(QualityIssue::Clipped);
        penalty += PENALTY_CLIPPED;
    }

    let dictionary_component = if checked == 0 {
        0.0
    } else {
        ramp(dictionary_ratio, DICTIONARY_FLOOR, DICTIONARY_FULL)
    };
    let score = (WEIGHT_CONFIDENCE.mul_add(
        ramp(mean_confidence, CONFIDENCE_FLOOR, CONFIDENCE_FULL),
        WEIGHT_DICTIONARY.mul_add(dictionary_component, WEIGHT_TEXT * text_component),
    ) - penalty)
        .clamp(0.0, 1.0);

    let mut grade = if word_count == 0
        || mean_confidence < UNUSABLE_CONFIDENCE
        || suspect_lines > SUSPECT_LINES_POOR
    {
        QualityGrade::Poor
    } else if score >= GOOD_SCORE {
        QualityGrade::Good
    } else if score >= ACCEPTABLE_SCORE {
        QualityGrade::Acceptable
    } else {
        QualityGrade::Poor
    };
    let capped = issues.iter().any(|issue| {
        matches!(
            issue,
            QualityIssue::LowConfidence
                | QualityIssue::Garbled
                | QualityIssue::LittleText
                | QualityIssue::Clipped
        )
    });
    if capped {
        grade = grade.min(QualityGrade::Acceptable);
    }
    issues.sort_unstable();
    PageQuality {
        score,
        grade,
        mean_confidence,
        dictionary_ratio,
        word_count,
        issues,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::*;

    fn all_lines(ocr: &PageOcr) -> Vec<u32> {
        (0..u32::try_from(ocr.lines.len()).unwrap()).collect()
    }

    fn sharp() -> FrameMetrics {
        FrameMetrics {
            sharpness: 300.0,
            ..FrameMetrics::default()
        }
    }

    #[test]
    fn clean_full_page_is_good() {
        let ocr = page(body(28, BODY_TOP, 92.0));
        let quality = grade(&ocr, &all_lines(&ocr), true, &sharp());
        assert_eq!(quality.grade, QualityGrade::Good);
        assert!(quality.score >= 0.95, "{quality:?}");
        assert_eq!(quality.issues, Vec::<QualityIssue>::new());
        assert_eq!(quality.word_count, 28 * 11);
        assert!((quality.dictionary_ratio - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn missing_number_alone_keeps_good() {
        let ocr = page(body(28, BODY_TOP, 92.0));
        let quality = grade(&ocr, &all_lines(&ocr), false, &sharp());
        assert_eq!(quality.grade, QualityGrade::Good);
        assert_eq!(quality.issues, vec![QualityIssue::NoPageNumber]);
    }

    #[test]
    fn low_confidence_is_capped() {
        let ocr = page(body(28, BODY_TOP, 66.0));
        let quality = grade(&ocr, &all_lines(&ocr), true, &sharp());
        assert!(quality.issues.contains(&QualityIssue::LowConfidence));
        assert!(quality.grade <= QualityGrade::Acceptable);
        let ocr = page(body(28, BODY_TOP, 40.0));
        let quality = grade(&ocr, &all_lines(&ocr), true, &sharp());
        assert_eq!(quality.grade, QualityGrade::Poor);
    }

    #[test]
    fn garbled_text_is_poor() {
        let lines = (0..28)
            .map(|index| {
                text_line(
                    &[
                        "tbe", "rnoming", "carne", "slowiy", "ovcr", "tlie", "watcr", "aud",
                    ],
                    LEFT,
                    BODY_TOP + PITCH * index,
                    75.0,
                )
            })
            .collect();
        let ocr = page(lines);
        let quality = grade(&ocr, &all_lines(&ocr), true, &sharp());
        assert!(
            quality.issues.contains(&QualityIssue::Garbled),
            "{quality:?}"
        );
        assert!(quality.dictionary_ratio < 0.3);
        assert_eq!(quality.grade, QualityGrade::Poor);
    }

    #[test]
    fn little_text_mid_page_is_flagged() {
        let mut lines = body(2, 1200, 92.0);
        lines[1] = text_line(&["and", "then", "the"], LEFT, 1260, 92.0);
        let ocr = page(lines);
        let quality = grade(&ocr, &all_lines(&ocr), true, &sharp());
        assert!(
            quality.issues.contains(&QualityIssue::LittleText),
            "{quality:?}"
        );
        assert!(quality.grade < QualityGrade::Good);
    }

    #[test]
    fn chapter_end_is_not_little_text() {
        let mut lines = body(2, BODY_TOP, 92.0);
        lines.push(text_line(
            &["and", "that", "was", "the", "end."],
            LEFT,
            BODY_TOP + 120,
            92.0,
        ));
        let ocr = page(lines);
        let quality = grade(&ocr, &all_lines(&ocr), true, &sharp());
        assert!(
            !quality.issues.contains(&QualityIssue::LittleText),
            "{quality:?}"
        );
        assert_eq!(quality.grade, QualityGrade::Good);
    }

    #[test]
    fn capture_metrics_raise_issues() {
        let ocr = page(body(28, BODY_TOP, 92.0));
        let metrics = FrameMetrics {
            sharpness: 20.0,
            glare_fraction: 0.1,
            clipped: true,
            ..FrameMetrics::default()
        };
        let quality = grade(&ocr, &all_lines(&ocr), true, &metrics);
        assert_eq!(
            quality.issues,
            vec![
                QualityIssue::Blurry,
                QualityIssue::Glare,
                QualityIssue::Clipped
            ]
        );
        assert_eq!(quality.grade, QualityGrade::Acceptable);
        // Unmeasured sharpness (0) is not blur.
        let quality = grade(&ocr, &all_lines(&ocr), true, &FrameMetrics::default());
        assert_eq!(quality.issues, Vec::<QualityIssue>::new());
    }

    #[test]
    fn thresholds_are_ordered() {
        const { assert!(GOOD_SCORE > ACCEPTABLE_SCORE && ACCEPTABLE_SCORE > 0.0) };
    }

    #[test]
    fn empty_page_is_poor() {
        let ocr = page(Vec::new());
        let quality = grade(&ocr, &[], false, &sharp());
        assert_eq!(quality.grade, QualityGrade::Poor);
        assert!(quality.issues.contains(&QualityIssue::LittleText));
    }
}
