//! Hands and frame edges: words under an occluder are dropped (finger edges read as junk
//! glyphs), lines an occluder interrupts are split, and lines whose text runs on into an
//! area the shot did not see get [`OcrLine::cut_start`] / [`OcrLine::cut_end`].

// Pixel math: coordinates are far below 2^24.
#![allow(clippy::cast_precision_loss)]

use bocr_ocr_models::{BBox, OcrLine, OcrWord, PageOcr};
use bocr_vision_models::GrayImage;

/// Occluders are grown by this many median word heights before testing words: glyphs read
/// from a finger's soft edge sit just outside the box vision reports.
pub const OCCLUDER_PAD_HEIGHTS: f32 = 0.5;
/// An occluder within this many median word heights of a line's first (last) word, on the
/// line's row, hides the line's start (end).
pub const ADJACENT_HEIGHTS: f32 = 1.2;
/// Fraction of every text stretch inside an occluder that sound words must fill for the
/// occluder to be dropped as false (see [`trusted_occluders`]); word spaces take 15-30%.
pub const TRUSTED_COVER: f32 = 0.5;
/// A word is hidden when an occluder covers at least this fraction of its width.
///
/// Words only near an occluder are dropped when they look like junk (glyphs from a
/// finger's edge), so a false occluder along a gutter shadow costs no good words.
pub const MIN_COVERED: f32 = 0.3;
/// Words an occluder covers from this confidence (0-100) on that read as plausible text
/// are sound: evidence that the occluder did not hide them (see [`trusted_occluders`]).
pub const SOUND_CONFIDENCE: f32 = 50.0;
/// Words near (not under) an occluder are dropped below this confidence (0-100), or when
/// implausible.
const JUNK_CONFIDENCE: f32 = 30.0;
/// A line whose first (last) word sits within this many word heights of its column's
/// left (right) edge starts (ends) where the column does: an occluder next to it hides
/// nothing of it (paragraph indents are about 1.5).
const INSET_HEIGHTS: f32 = 2.5;
/// Lines (above and below) used to find a line's column edges.
const COLUMN_WINDOW: usize = 8;
/// A word at a line's end whose centre lies this many word heights outside the text
/// column (see [`trim_margin_debris`]) is in the margin.
pub const MARGIN_DEBRIS_HEIGHTS: f32 = 0.25;

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    Some(values[values.len() / 2])
}

/// Median word height of the page (pixels), at least 1.
#[must_use]
pub fn word_height(ocr: &PageOcr) -> f32 {
    let mut heights: Vec<f32> = ocr
        .lines
        .iter()
        .flat_map(|line| &line.words)
        .map(|word| word.bbox.height() as f32)
        .filter(|height| *height > 0.0)
        .collect();
    median(&mut heights).unwrap_or(1.0).max(1.0)
}

const fn intersects(a: &BBox, b: &BBox) -> bool {
    a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom
}

const fn grow(bbox: &BBox, by: i32) -> BBox {
    BBox {
        left: bbox.left - by,
        top: bbox.top - by,
        right: bbox.right + by,
        bottom: bbox.bottom + by,
    }
}

/// `occluded` grown by [`OCCLUDER_PAD_HEIGHTS`] word heights of `ocr`.
#[must_use]
pub fn padded(ocr: &PageOcr, occluded: &[BBox]) -> Vec<BBox> {
    #[allow(clippy::cast_possible_truncation)] // small pixel distances
    let pad = (word_height(ocr) * OCCLUDER_PAD_HEIGHTS).round() as i32;
    occluded.iter().map(|bbox| grow(bbox, pad)).collect()
}

/// Whether any of `occluders` covers part of the horizontal stretch `left..right` of the
/// row `top..bottom`.
#[must_use]
pub fn stretch_occluded(occluders: &[BBox], left: i32, right: i32, top: i32, bottom: i32) -> bool {
    let stretch = BBox {
        left,
        top,
        right,
        bottom,
    };
    right > left && occluders.iter().any(|bbox| intersects(bbox, &stretch))
}

fn piece(template: &OcrLine, words: Vec<OcrWord>, cut_start: bool, cut_end: bool) -> OcrLine {
    let bbox = words
        .iter()
        .skip(1)
        .fold(words[0].bbox, |acc, word| acc.union(&word.bbox));
    let confidence = words.iter().map(|word| word.confidence).sum::<f32>() / words.len() as f32;
    OcrLine {
        words,
        confidence,
        bbox,
        paragraph: template.paragraph,
        block: template.block,
        layout_suspect: false,
        cut_start,
        cut_end,
    }
}

/// Fraction of `word`'s width covered by `bbox` (0 when they do not share rows).
fn covered_fraction(bbox: &BBox, word: &BBox) -> f32 {
    let rows = bbox.bottom.min(word.bottom) - bbox.top.max(word.top);
    if rows * 2 < word.height() {
        return 0.0;
    }
    let width = bbox.right.min(word.right) - bbox.left.max(word.left);
    width.max(0) as f32 / word.width().max(1) as f32
}

/// Whether a word near an occluder looks like glyphs read from a finger's edge: very low
/// confidence ([`JUNK_CONFIDENCE`]) or implausible text.
fn is_junk(word: &OcrWord) -> bool {
    word.confidence < JUNK_CONFIDENCE
        || bocr_lexicon::assess_word(&word.text).score < bocr_lexicon::IMPLAUSIBLE_WORD
}

/// Whether a word reads as real text: confident and plausible.
fn is_sound(word: &OcrWord) -> bool {
    word.confidence >= SOUND_CONFIDENCE
        && bocr_lexicon::assess_word(&word.text).score >= bocr_lexicon::IMPLAUSIBLE_WORD
}

/// Left and right edge of each line's column: the 20th / 80th percentile of the line
/// starts / ends among the [`COLUMN_WINDOW`] lines above and below that share part of its
/// width.
fn column_edges(lines: &[OcrLine]) -> Vec<(i32, i32)> {
    lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let window =
                index.saturating_sub(COLUMN_WINDOW)..(index + COLUMN_WINDOW + 1).min(lines.len());
            let neighbours: Vec<&BBox> = lines[window]
                .iter()
                .map(|other| &other.bbox)
                .filter(|other| other.left < line.bbox.right && line.bbox.left < other.right)
                .collect();
            let mut lefts: Vec<i32> = neighbours.iter().map(|b| b.left).collect();
            let mut rights: Vec<i32> = neighbours.iter().map(|b| b.right).collect();
            lefts.sort_unstable();
            rights.sort_unstable();
            (
                lefts
                    .get(lefts.len() / 5)
                    .copied()
                    .unwrap_or(line.bbox.left),
                rights
                    .get(rights.len() - 1 - rights.len() / 5)
                    .copied()
                    .unwrap_or(line.bbox.right),
            )
        })
        .collect()
}

/// Left and right edge of the text column around each line, from where the sound words
/// (see [`is_sound`]) of the [`COLUMN_WINDOW`] lines above and below start and end (20th /
/// 80th percentile), and whether those lines end together (justified: their 20th and
/// 80th percentile ends within `justified` pixels); `None` when no nearby line has a sound
/// word.
fn sound_column_edges(lines: &[OcrLine], justified: f32) -> Vec<Option<(i32, i32, bool)>> {
    let spans: Vec<Option<(i32, i32)>> = lines
        .iter()
        .map(|line| {
            let first = line.words.iter().find(|word| is_sound(word))?;
            let last = line.words.iter().rev().find(|word| is_sound(word))?;
            Some((first.bbox.left, last.bbox.right))
        })
        .collect();
    (0..lines.len())
        .map(|index| {
            let window =
                index.saturating_sub(COLUMN_WINDOW)..(index + COLUMN_WINDOW + 1).min(lines.len());
            let (mut lefts, mut rights): (Vec<i32>, Vec<i32>) =
                spans[window].iter().flatten().copied().unzip();
            if lefts.is_empty() {
                return None;
            }
            lefts.sort_unstable();
            rights.sort_unstable();
            let right = rights[rights.len() - 1 - rights.len() / 5];
            Some((
                lefts[lefts.len() / 5],
                right,
                (right - rights[rights.len() / 5]) as f32 <= justified,
            ))
        })
        .collect()
}

/// Whether a word is a lone dash (a hyphen or dash that may hang past the column edge).
fn is_dash(word: &OcrWord) -> bool {
    !word.text.is_empty()
        && word
            .text
            .chars()
            .all(|c| matches!(c, '-' | '\u{2010}'..='\u{2015}'))
}

/// Drops margin debris (the facing page's edge, the book's edge, specks).
///
/// Debris is the words at the start (end) of a line whose centre lies more than
/// [`MARGIN_DEBRIS_HEIGHTS`] word heights left (right) of the text column the nearby
/// lines' sound words span and that are not sound dictionary words or numbers: read as
/// "nL", "\\", "=“". A line lying wholly beside the column ("SSS") is dropped. The right
/// edge only counts where the nearby lines end together (justified text; with a ragged
/// right a long line is not debris). Lines left with no words are removed. Words inside
/// the column are never touched.
pub fn trim_margin_debris(ocr: &mut PageOcr) {
    let height = word_height(ocr);
    let margin = height * MARGIN_DEBRIS_HEIGHTS;
    let edges = sound_column_edges(&ocr.lines, height);
    let centre = |word: &OcrWord| (word.bbox.left + word.bbox.right) as f32 / 2.0;
    let debris = |word: &OcrWord| {
        let kept = is_dash(word)
            || (is_sound(word)
                && (bocr_lexicon::is_word(&word.text)
                    || word.text.chars().any(|c| c.is_ascii_digit())));
        !kept
    };
    for (line, edges) in ocr.lines.iter_mut().zip(edges) {
        let Some((left, right, justified)) = edges else {
            continue;
        };
        // A whole line beside the column is not this page's text.
        let beside = (line.bbox.right as f32) < left as f32 - margin
            || (justified && line.bbox.left as f32 > right as f32 + margin);
        if beside {
            line.words.clear();
            continue;
        }
        let before = line.words.len();
        let leading = line
            .words
            .iter()
            .take_while(|word| centre(word) < left as f32 - margin && debris(word))
            .count();
        line.words.drain(..leading);
        let trailing = line
            .words
            .iter()
            .rev()
            .take_while(|word| justified && centre(word) > right as f32 + margin && debris(word))
            .count();
        line.words.truncate(line.words.len() - trailing);
        if line.words.len() != before && !line.words.is_empty() {
            line.bbox = line
                .words
                .iter()
                .skip(1)
                .fold(line.words[0].bbox, |bbox, word| bbox.union(&word.bbox));
            line.confidence = line.words.iter().map(|word| word.confidence).sum::<f32>()
                / line.words.len() as f32;
        }
    }
    let before = ocr.lines.len();
    ocr.lines.retain(|line| !line.words.is_empty());
    if ocr.lines.len() != before {
        log::debug!(
            "ocr.margin_debris lines_removed={}",
            before - ocr.lines.len()
        );
    }
}

/// The occluders of `occluded` that really hide text.
///
/// On each text row crossing a box, the stretch of the box within the text block (20th
/// percentile of row starts to 80th of row ends) is measured; when sound words (confident, plausible) fill at
/// least [`TRUSTED_COVER`] of every such stretch (at least two word heights in all), the
/// text runs straight through the box: it hid nothing (a shadow or the page edge taken for
/// a hand) and is dropped. Under a real hand some row is empty there (the bounding box of
/// a slanted finger also holds visible text, so the emptiest row decides). A box reaching
/// no more than a word height into the text block's width lies in the side margin and
/// hides no text: it is dropped too.
#[must_use]
pub fn trusted_occluders(ocr: &PageOcr, occluded: &[BBox]) -> Vec<BBox> {
    let height = word_height(ocr);
    let rows = crate::layout::rows(&ocr.lines);
    // The text block's edges: margins outside it hide nothing, empty stretches inside it
    // do (a hand over line starts or ends).
    let mut lefts: Vec<i32> = rows.iter().map(|row| row.bbox.left).collect();
    let mut rights: Vec<i32> = rows.iter().map(|row| row.bbox.right).collect();
    lefts.sort_unstable();
    rights.sort_unstable();
    let (Some(&block_left), Some(&block_right)) = (
        lefts.get(lefts.len() / 5),
        rights.get(rights.len().saturating_sub(1 + rights.len() / 5)),
    ) else {
        return occluded.to_vec();
    };
    let trusted: Vec<BBox> = occluded
        .iter()
        .filter(|bbox| {
            let (mut seen, mut thinnest) = (0.0_f32, 1.0_f32);
            for row in &rows {
                let overlap = bbox.bottom.min(row.bbox.bottom) - bbox.top.max(row.bbox.top);
                if overlap * 2 < row.bbox.height() {
                    continue;
                }
                let words = row.words(&ocr.lines);
                let (left, right) = (bbox.left.max(block_left), bbox.right.min(block_right));
                if (right - left) as f32 <= height {
                    continue;
                }
                let covered = words
                    .iter()
                    .filter(|word| is_sound(word))
                    .map(|word| (word.bbox.right.min(right) - word.bbox.left.max(left)).max(0))
                    .sum::<i32>() as f32;
                seen += (right - left) as f32;
                thinnest = thinnest.min(covered / (right - left) as f32);
            }
            let in_block = (bbox.right.min(block_right) - bbox.left.max(block_left)) as f32;
            in_block > height && !(seen >= 2.0 * height && thinnest >= TRUSTED_COVER)
        })
        .copied()
        .collect();
    if trusted.len() < occluded.len() {
        log::debug!(
            "ocr.occlusion.untrusted dropped={} kept={}",
            occluded.len() - trusted.len(),
            trusted.len()
        );
    }
    trusted
}

/// Removes what lies under `occluded` (page pixels) from `ocr`.
///
/// Occluders over readable text are ignored ([`trusted_occluders`]). Words an occluder
/// covers ([`MIN_COVERED`] of their width) are dropped, and so are junk words (very low
/// confidence or implausible) within [`OCCLUDER_PAD_HEIGHTS`] of one (glyphs from a
/// finger's edge). A line is split where an occluder interrupts it, and line
/// pieces that run on under an occluder are marked cut at that end; an occluder right next
/// to a line's first or last word marks it cut too, unless the line starts (ends) at its
/// column's edge. Lines left without words are removed. Idempotent.
pub fn apply_occlusion(ocr: &mut PageOcr, occluded: &[BBox]) {
    if occluded.is_empty() || ocr.lines.is_empty() {
        return;
    }
    let occluded = &trusted_occluders(ocr, occluded);
    let height = word_height(ocr);
    let boxes = padded(ocr, occluded);
    #[allow(clippy::cast_possible_truncation)] // small pixel distances
    let adjacent = (height * ADJACENT_HEIGHTS).round() as i32;
    let hidden = |word: &OcrWord| {
        let covered = occluded
            .iter()
            .any(|bbox| covered_fraction(bbox, &word.bbox) >= MIN_COVERED);
        let near = boxes.iter().any(|bbox| intersects(bbox, &word.bbox));
        covered || (near && is_junk(word))
    };
    #[allow(clippy::cast_possible_truncation)] // small pixel distances
    let inset = (height * INSET_HEIGHTS).round() as i32;
    let edges = column_edges(&ocr.lines);
    let mut dropped = 0_usize;
    let mut out = Vec::with_capacity(ocr.lines.len());
    for (line_index, line) in std::mem::take(&mut ocr.lines).into_iter().enumerate() {
        let (column_left, column_right) = edges[line_index];
        let (top, bottom) = (line.bbox.top, line.bbox.bottom);
        let mut pieces: Vec<(Vec<OcrWord>, bool, bool)> = Vec::new();
        let mut current: Vec<OcrWord> = Vec::new();
        let mut start_cut = line.cut_start;
        let mut trailing_hidden = false;
        for word in &line.words {
            if hidden(word) {
                dropped += 1;
                trailing_hidden = true;
                if !current.is_empty() {
                    pieces.push((std::mem::take(&mut current), start_cut, true));
                }
                start_cut = true;
                continue;
            }
            trailing_hidden = false;
            if let Some(previous) = current.last()
                && occluded.iter().any(|bbox| {
                    (bbox.bottom.min(bottom) - bbox.top.max(top)) * 2 >= bottom - top
                        && bbox.left < word.bbox.left
                        && previous.bbox.right < bbox.right
                })
            {
                pieces.push((std::mem::take(&mut current), start_cut, true));
                start_cut = true;
            }
            current.push(word.clone());
        }
        if !current.is_empty() {
            pieces.push((current, start_cut, line.cut_end || trailing_hidden));
        }
        let count = pieces.len();
        for (index, (words, mut cut_start, mut cut_end)) in pieces.into_iter().enumerate() {
            let (first, last) = (&words[0].bbox, &words[words.len() - 1].bbox);
            if index == 0 {
                cut_start |= first.left > column_left + inset
                    && stretch_occluded(&boxes, first.left - adjacent, first.left, top, bottom);
            }
            if index + 1 == count {
                cut_end |= last.right < column_right - inset
                    && stretch_occluded(&boxes, last.right, last.right + adjacent, top, bottom);
            }
            let unchanged = count == 1
                && words.len() == line.words.len()
                && cut_start == line.cut_start
                && cut_end == line.cut_end;
            if unchanged {
                out.push(line.clone());
            } else {
                out.push(piece(&line, words, cut_start, cut_end));
            }
        }
    }
    if dropped > 0 {
        log::debug!(
            "ocr.occlusion occluders={} dropped_words={dropped} lines={}",
            occluded.len(),
            out.len()
        );
    }
    ocr.lines = out;
}

/// Border columns checked for ink at a line's row.
const BORDER_COLUMNS: usize = 2;
/// A line's row band needs ink at the border on at least this fraction of its rows...
pub const BORDER_INK_ROWS: f32 = 0.15;
/// ...and the gaps just above and below it at most this much (a shadow or page edge along
/// the border is dark there too).
const BORDER_GAP_ROWS: f32 = 0.05;

/// Fraction of `rows` whose border columns (left or right) are darker than `threshold`.
fn border_ink(page: &GrayImage, rows: std::ops::Range<usize>, left: bool, threshold: u8) -> f32 {
    let width = page.width as usize;
    let columns = if left {
        0..BORDER_COLUMNS.min(width)
    } else {
        width.saturating_sub(BORDER_COLUMNS)..width
    };
    let total = rows.len();
    if total == 0 {
        return 0.0;
    }
    let dark = rows
        .filter(|y| {
            columns
                .clone()
                .any(|x| page.data.get(y * width + x).is_some_and(|v| *v < threshold))
        })
        .count();
    dark as f32 / total as f32
}

/// Darkness threshold between paper and ink of a line: the paper level (upper quartile)
/// and ink level (darkest twentieth) of its box, split 60/40 towards the paper.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // pixel values
fn ink_threshold(page: &GrayImage, bbox: &BBox) -> Option<u8> {
    let width = page.width as usize;
    let height = page.height as usize;
    let (left, right) = (
        usize::try_from(bbox.left.max(0)).ok()?.min(width),
        usize::try_from(bbox.right.max(0)).ok()?.min(width),
    );
    let (top, bottom) = (
        usize::try_from(bbox.top.max(0)).ok()?.min(height),
        usize::try_from(bbox.bottom.max(0)).ok()?.min(height),
    );
    let mut histogram = [0_u32; 256];
    let mut count = 0_u32;
    for y in top..bottom {
        for value in &page.data[y * width + left..y * width + right] {
            histogram[usize::from(*value)] += 1;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let quantile = |q: f32| {
        let target = (count as f32 * q) as u32;
        let mut seen = 0;
        for (value, n) in histogram.iter().enumerate() {
            seen += n;
            if seen > target {
                return value as f32;
            }
        }
        255.0
    };
    let (ink, paper) = (quantile(0.05), quantile(0.75));
    (paper - ink >= 30.0).then(|| (0.6f32.mul_add(paper - ink, ink)).round() as u8)
}

/// Marks lines cut by the image's left or right edge.
///
/// Only when the print continues beyond the edge, i.e. ink touches the border columns on at least [`BORDER_INK_ROWS`] of
/// the line's rows while the gaps just above and below the line stay clear there (a shadow,
/// the page edge or the table along the border is dark in the gaps too). A line whose
/// first word merely sits near the edge (a tight crop) is complete. `page` is the image the
/// line boxes refer to.
pub fn mark_edge_cuts(ocr: &mut PageOcr, page: &GrayImage) {
    let (Ok(width), Ok(rows)) = (i32::try_from(page.width), usize::try_from(page.height)) else {
        return;
    };
    if width == 0 || rows == 0 {
        return;
    }
    #[allow(clippy::cast_possible_truncation)] // small pixel distances
    let near = word_height(ocr).round() as i32;
    let band = |top: i32, bottom: i32| {
        usize::try_from(top.max(0)).unwrap_or(0).min(rows)
            ..usize::try_from(bottom.max(0)).unwrap_or(0).min(rows)
    };
    for line in &mut ocr.lines {
        let bbox = line.bbox;
        let gap = (bbox.height() / 3).max(2);
        let ends = [
            (
                true,
                line.words.first().is_some_and(|w| w.bbox.left <= near),
            ),
            (
                false,
                line.words
                    .last()
                    .is_some_and(|w| w.bbox.right >= width - near),
            ),
        ];
        for (left, near_edge) in ends {
            if !near_edge {
                continue;
            }
            let Some(threshold) = ink_threshold(page, &bbox) else {
                continue;
            };
            let inside = border_ink(page, band(bbox.top, bbox.bottom), left, threshold);
            let above = border_ink(page, band(bbox.top - gap, bbox.top), left, threshold);
            let below = border_ink(page, band(bbox.bottom, bbox.bottom + gap), left, threshold);
            let gaps = above.max(below);
            let allowed = BORDER_GAP_ROWS.max(inside / 3.0);
            if inside >= BORDER_INK_ROWS && gaps <= allowed {
                if left {
                    line.cut_start = true;
                } else {
                    line.cut_end = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::*;

    fn hand(left: i32, top: i32, right: i32, bottom: i32) -> BBox {
        BBox {
            left,
            top,
            right,
            bottom,
        }
    }

    #[test]
    fn words_under_a_hand_are_dropped_and_lines_split() {
        let mut ocr = page(body(6, BODY_TOP, 92.0));
        let before: Vec<usize> = ocr.lines.iter().map(|line| line.words.len()).collect();
        // A finger across the middle of lines 2 and 3.
        let finger = hand(
            700,
            BODY_TOP + 2 * PITCH,
            820,
            BODY_TOP + 3 * PITCH + LINE_HEIGHT,
        );
        smudge(&mut ocr, &finger);
        apply_occlusion(&mut ocr, &[finger]);
        assert_eq!(ocr.lines.len(), 8, "lines 2 and 3 split in two");
        for line in &ocr.lines[2..6] {
            assert!(
                line.words
                    .iter()
                    .all(|word| covered_fraction(&finger, &word.bbox) < MIN_COVERED),
                "{line:?}"
            );
        }
        assert!(ocr.lines[2].cut_end && !ocr.lines[2].cut_start);
        assert!(ocr.lines[3].cut_start && !ocr.lines[3].cut_end);
        assert!(!ocr.lines[0].cut_start && !ocr.lines[0].cut_end);
        assert_eq!(ocr.lines[0].words.len(), before[0]);
        let kept: usize = ocr.lines.iter().map(|line| line.words.len()).sum();
        assert!(kept < before.iter().sum::<usize>());
        // Applying again changes nothing.
        let again = {
            let mut copy = ocr.clone();
            apply_occlusion(&mut copy, &[finger]);
            copy
        };
        assert_eq!(again, ocr);
    }

    #[test]
    fn hand_over_line_ends_cuts_them() {
        let mut ocr = page(body(4, BODY_TOP, 92.0));
        let right = ocr.lines[1].bbox.right.min(ocr.lines[2].bbox.right);
        let palm = hand(
            right - 150,
            BODY_TOP + PITCH,
            i32::try_from(WIDTH).unwrap(),
            BODY_TOP + 2 * PITCH + 30,
        );
        smudge(&mut ocr, &palm);
        apply_occlusion(&mut ocr, &[palm]);
        assert_eq!(ocr.lines.len(), 4);
        assert!(ocr.lines[1].cut_end && ocr.lines[2].cut_end);
        assert!(!ocr.lines[0].cut_end && !ocr.lines[3].cut_end);
    }

    #[test]
    fn hand_next_to_a_line_start_cuts_it_only_inside_the_column() {
        let mut lines = body(12, BODY_TOP, 92.0);
        // Line 5 starts well inside the column: its first words are under the thumb.
        for word in &mut lines[5].words {
            word.bbox.left += 200;
            word.bbox.right += 200;
        }
        lines[5].bbox.left += 200;
        let mut ocr = page(lines);
        let in_margin = hand(LEFT - 60, BODY_TOP, LEFT - 25, BODY_TOP + LINE_HEIGHT);
        let in_column = hand(
            LEFT,
            BODY_TOP + 5 * PITCH,
            LEFT + 170,
            BODY_TOP + 5 * PITCH + 40,
        );
        apply_occlusion(&mut ocr, &[in_margin, in_column]);
        assert!(
            !ocr.lines[0].cut_start,
            "the line starts at the column edge"
        );
        assert!(ocr.lines[5].cut_start);
        assert!(!ocr.lines[1].cut_start && !ocr.lines[6].cut_start);
    }

    #[test]
    fn occluder_over_readable_text_is_not_trusted() {
        let mut ocr = page(body(6, BODY_TOP, 92.0));
        let before = ocr.clone();
        // A shaded page edge reported as a hand over the first two words of every line.
        let shadow = hand(LEFT - 100, BODY_TOP, LEFT + 170, BODY_TOP + 6 * PITCH);
        assert_eq!(trusted_occluders(&ocr, &[shadow]), Vec::<BBox>::new());
        apply_occlusion(&mut ocr, &[shadow]);
        assert_eq!(ocr, before);
        // Under a real hand the words are junk or absent: the box stays.
        let mut covered = page(body(6, BODY_TOP, 92.0));
        for line in &mut covered.lines {
            for word in line.words.iter_mut().filter(|w| w.bbox.left < LEFT + 170) {
                word.text = "~|".to_string();
                word.confidence = 20.0;
            }
        }
        assert_eq!(trusted_occluders(&covered, &[shadow]), vec![shadow]);
    }

    #[test]
    fn sound_words_next_to_a_false_occluder_are_kept() {
        // A gutter shadow taken for a hand, ending a few pixels into the first words.
        let mut ocr = page(body(6, BODY_TOP, 92.0));
        let before = ocr.clone();
        let shadow = hand(LEFT - 160, BODY_TOP - 40, LEFT + 6, BODY_TOP + 6 * PITCH);
        apply_occlusion(&mut ocr, &[shadow]);
        assert_eq!(
            ocr.lines.iter().map(|l| l.words.len()).collect::<Vec<_>>(),
            before
                .lines
                .iter()
                .map(|l| l.words.len())
                .collect::<Vec<_>>()
        );
        assert!(ocr.lines.iter().all(|line| !line.cut_start));
    }

    /// A white page with glyph-like strokes in every word box of `ocr`.
    fn printed(ocr: &PageOcr) -> GrayImage {
        let mut image = GrayImage::filled(WIDTH, HEIGHT, 235);
        let width = WIDTH as usize;
        for word in ocr.lines.iter().flat_map(|line| &line.words) {
            let b = word.bbox;
            for y in (b.top + 6).max(0)..(b.bottom - 6) {
                for x in b.left.max(0)..b.right.min(i32::try_from(WIDTH).unwrap()) {
                    // Strokes; a glyph cut by the border is ink up to the border.
                    if x % 6 < 3 || x >= i32::try_from(WIDTH).unwrap() - 2 {
                        image.data
                            [usize::try_from(y).unwrap() * width + usize::try_from(x).unwrap()] =
                            30;
                    }
                }
            }
        }
        image
    }

    #[test]
    fn edge_cuts_need_ink_at_the_border() {
        let mut lines = body(4, BODY_TOP, 92.0);
        // Cut by the crop: print runs into the left border.
        lines[0] = text_line(&["ristian", "form", "of"], 0, BODY_TOP, 80.0);
        // A complete line of a tight crop: starts a few pixels from the edge.
        lines[1] = text_line(
            &["women", "in", "a", "household"],
            4,
            BODY_TOP + PITCH,
            80.0,
        );
        let mut ocr = page(lines);
        // Cut at the right edge.
        let last = ocr.lines[2].words.len() - 1;
        ocr.lines[2].words[last].bbox.right = i32::try_from(WIDTH).unwrap();
        let image = printed(&ocr);
        mark_edge_cuts(&mut ocr, &image);
        assert!(ocr.lines[0].cut_start && !ocr.lines[0].cut_end);
        assert!(!ocr.lines[1].cut_start, "a tight crop is not a cut");
        assert!(!ocr.lines[2].cut_start && ocr.lines[2].cut_end);
        assert!(!ocr.lines[3].cut_start && !ocr.lines[3].cut_end);
    }

    #[test]
    fn a_dark_border_is_not_print() {
        let mut lines = body(4, BODY_TOP, 92.0);
        lines[0] = text_line(&["women", "in", "a", "household"], 2, BODY_TOP, 80.0);
        let mut ocr = page(lines);
        let mut image = printed(&ocr);
        // The table along the left border, all the way down.
        for y in 0..HEIGHT as usize {
            image.data[y * WIDTH as usize] = 20;
            image.data[y * WIDTH as usize + 1] = 20;
        }
        mark_edge_cuts(&mut ocr, &image);
        assert!(ocr.lines.iter().all(|line| !line.cut_start));
    }

    #[test]
    fn margin_debris_is_trimmed_and_text_kept() {
        // Justified lines.
        let texts = [
            "the", "morning", "came", "slowly", "over", "the", "water", "and",
        ];
        let mut lines: Vec<OcrLine> = (0..12)
            .map(|index| text_line(&texts, LEFT, BODY_TOP + PITCH * index, 92.0))
            .collect();
        // Debris left of the column glued to line 2, right of it on line 5, a junk line in
        // the left margin, and a low-confidence real word inside the column on line 8.
        lines[2]
            .words
            .insert(0, word("nL", 40, BODY_TOP + 2 * PITCH, 170, 3.0));
        let top5 = BODY_TOP + 5 * PITCH;
        let end = lines[5].bbox.right;
        lines[5]
            .words
            .push(word("sak", end + 60, top5, end + 160, 0.0));
        lines[5] = line(lines[5].words.clone());
        // A line of its own right of the column.
        lines.insert(6, text_line(&["SSS"], end + 60, top5 + 30, 78.0));
        lines[2] = line(lines[2].words.clone());
        lines.insert(
            11,
            text_line(&["Sena"], 30, BODY_TOP + 10 * PITCH - 30, 21.0),
        );
        lines[9].words[0].confidence = 20.0;
        let mut ocr = page(lines);
        trim_margin_debris(&mut ocr);
        assert_eq!(ocr.lines.len(), 12, "the junk lines are gone");
        assert_eq!(ocr.lines[2].words.len(), 8);
        assert_eq!(ocr.lines[2].bbox.left, LEFT);
        assert_eq!(ocr.lines[5].words.len(), 8);
        assert_eq!(ocr.lines[8].words.len(), 8, "words inside the column stay");
    }

    #[test]
    fn a_long_line_in_ragged_text_is_not_debris() {
        // The fixture body is ragged right; a line running well past the others ends in a
        // word that is not in the dictionary.
        let mut lines = body(10, BODY_TOP, 92.0);
        let top = BODY_TOP + 4 * PITCH;
        let end = lines.iter().map(|line| line.bbox.right).max().unwrap();
        lines[4]
            .words
            .push(word("Nazianzus", end + 30, top, end + 230, 45.0));
        lines[4] = line(lines[4].words.clone());
        let before = lines[4].words.len();
        let mut ocr = page(lines);
        trim_margin_debris(&mut ocr);
        assert_eq!(ocr.lines[4].words.len(), before);
    }

    #[test]
    fn hanging_dashes_and_sound_words_stay() {
        let mut lines = body(8, BODY_TOP, 92.0);
        let top = BODY_TOP + 3 * PITCH;
        let end = lines[3].words.last().unwrap().bbox.right;
        lines[3]
            .words
            .push(word("\u{2014}", end + 40, top, end + 80, 20.0));
        lines[3] = line(lines[3].words.clone());
        lines[4].words.insert(
            0,
            word("I", LEFT - 60, BODY_TOP + 4 * PITCH, LEFT - 45, 95.0),
        );
        lines[4] = line(lines[4].words.clone());
        let mut ocr = page(lines);
        trim_margin_debris(&mut ocr);
        assert_eq!(ocr.lines[3].words.len(), 12);
        assert_eq!(ocr.lines[4].words.len(), 12);
    }
}
