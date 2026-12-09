//! Two text columns in one page image: a safety net for cut-outs that still contain part of
//! the neighbouring page (the spread was not split), which single-column segmentation would
//! weave together line by line.
//!
//! The gap is found from the word boxes of a first OCR pass: the page is cut into
//! horizontal bands a few lines high, each band contributes the word-free vertical runs
//! between its words, and a gap is a chain of such runs through most bands that drifts only
//! slowly sideways (page tilt and curl make it slant and bend). Each column can then be read
//! on its own with the other side painted over in paper colour.

// Pixel math: coordinates are far below 2^24.
#![allow(clippy::cast_precision_loss)]

use bocr_ocr_models::{OcrLine, OcrWord};
use bocr_vision_models::GrayImage;

/// Words below this confidence are ignored when looking for a column gap (glyphs read
/// from the gutter shadow or fingers would bridge it).
const MIN_WORD_CONFIDENCE: f32 = 40.0;
/// Band height in median word heights.
const BAND_HEIGHTS: f32 = 3.0;
/// Narrowest word-free run (median word heights) that can be part of a column gap: a
/// gutter is wider than any word space (real ones measured about 3).
const MIN_GAP_HEIGHTS: f32 = 1.2;
/// Masking starts at least this many word heights (and a third of the gap) outside the
/// kept column, inside the gap, so curled line starts survive and the gutter shadow and the
/// other column are painted over.
const MASK_MARGIN_HEIGHTS: f32 = 0.3;
/// Rows over which the paper colour used for masking is averaged (each side).
const PAPER_SMOOTHING_ROWS: usize = 16;
/// Narrowest run used to place the gap in bands the chain does not cover.
const NARROW_GAP_HEIGHTS: f32 = 0.5;
/// Fewest words on each side of a run within one band.
const MIN_BAND_WORDS: usize = 1;
/// Largest sideways drift of the gap between consecutive chained bands (word heights).
const MAX_DRIFT_HEIGHTS: f32 = 1.5;
/// Bands without a usable run the chain may skip (a finger, a short paragraph end).
const MAX_SKIPPED_BANDS: usize = 3;
/// Fewest bands in a gap chain, and the fraction of the bands holding text it must cover.
const MIN_CHAIN_BANDS: usize = 5;
const MIN_CHAIN_FRACTION: f32 = 0.35;
/// Fewest words on each side of the gap over the whole page.
const MIN_COLUMN_WORDS: usize = 15;
/// A column narrower than this fraction of the image whose lines mostly touch the outer
/// image edge is a cut-off strip of the neighbouring page.
pub const NEIGHBOUR_STRIP_WIDTH: f32 = 0.35;
/// Fraction of a strip's bands whose outermost word touches the image edge for it to count
/// as cut off.
const CUT_BANDS_FRACTION: f32 = 0.5;
/// Words within this fraction of the image width from its edge touch it.
const EDGE_FRACTION: f32 = 0.02;

/// A vertical gap between two text columns and which columns to read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnSplit {
    /// The gap's extent (`left..right`, no text in between) for every image row.
    pub gap: Vec<(i32, i32)>,
    /// Distance (pixels) from the kept column's edge at which masking the other side
    /// starts.
    pub margin: i32,
    /// Read the column left of the gap (false: a cut-off strip of the neighbouring page).
    pub keep_left: bool,
    /// Read the column right of the gap.
    pub keep_right: bool,
}

#[derive(Clone, Copy, Debug)]
struct Run {
    band: usize,
    left: i32,
    right: i32,
}

impl Run {
    const fn centre(&self) -> i32 {
        i32::midpoint(self.left, self.right)
    }
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    Some(values[values.len() / 2])
}

const fn centre_y(word: &OcrWord) -> i32 {
    i32::midpoint(word.bbox.top, word.bbox.bottom)
}

/// Word-free runs of one band with enough words on both sides.
fn band_runs(band: usize, words: &[&OcrWord], width: i32, min_gap: i32) -> Vec<Run> {
    let Ok(size) = usize::try_from(width) else {
        return Vec::new();
    };
    let mut covered = vec![false; size];
    for word in words {
        let (left, right) = (
            word.bbox.left.clamp(0, width),
            word.bbox.right.clamp(0, width),
        );
        for x in left..right {
            covered[usize::try_from(x).unwrap_or(0)] = true;
        }
    }
    let first = words.iter().map(|w| w.bbox.right).min().unwrap_or(width);
    let last = words.iter().map(|w| w.bbox.left).max().unwrap_or(0);
    let mut runs = Vec::new();
    let mut x = 0;
    while x < width {
        if covered[usize::try_from(x).unwrap_or(0)] {
            x += 1;
            continue;
        }
        let start = x;
        while x < width && !covered[usize::try_from(x).unwrap_or(0)] {
            x += 1;
        }
        if start < first || x > last || x - start < min_gap {
            continue;
        }
        let before = words.iter().filter(|w| w.bbox.right <= start).count();
        let after = words.iter().filter(|w| w.bbox.left >= x).count();
        if before >= MIN_BAND_WORDS && after >= MIN_BAND_WORDS {
            runs.push(Run {
                band,
                left: start,
                right: x,
            });
        }
    }
    runs
}

/// Longest chain of runs through consecutive bands (skipping a few) with little drift.
fn longest_chain(runs: &[Run], drift: i32) -> Vec<Run> {
    let mut best: Vec<(usize, Option<usize>)> = Vec::with_capacity(runs.len());
    for (index, run) in runs.iter().enumerate() {
        let parent = (0..index)
            .filter(|&other| {
                let previous = &runs[other];
                previous.band < run.band
                    && run.band - previous.band <= MAX_SKIPPED_BANDS + 1
                    && (previous.centre() - run.centre()).abs() <= drift
            })
            .max_by_key(|&other| best[other].0);
        best.push(parent.map_or((1, None), |parent| (best[parent].0 + 1, Some(parent))));
    }
    let Some(mut cursor) = (0..runs.len()).max_by_key(|&index| best[index].0) else {
        return Vec::new();
    };
    let mut chain = vec![runs[cursor]];
    while let Some(parent) = best[cursor].1 {
        chain.push(runs[parent]);
        cursor = parent;
    }
    chain.reverse();
    chain
}

/// Least-squares line `x = a + b * y` through `points` (`(y, x)`).
fn fit(points: &[(i32, i32)]) -> (f32, f32) {
    let n = points.len().max(1) as f32;
    let mean_y = points.iter().map(|p| p.0 as f32).sum::<f32>() / n;
    let mean_x = points.iter().map(|p| p.1 as f32).sum::<f32>() / n;
    let (mut covariance, mut variance) = (0.0, 0.0);
    for (y, x) in points {
        let dy = *y as f32 - mean_y;
        covariance = dy.mul_add(*x as f32 - mean_x, covariance);
        variance = dy.mul_add(dy, variance);
    }
    let slope = if variance > 0.0 {
        covariance / variance
    } else {
        0.0
    };
    (slope.mul_add(-mean_y, mean_x), slope)
}

/// The gap's extent (`left..right`) for every row. Bands outside the chain (and skipped
/// inside it) take a narrower word-free run near the trend of the chain when there is one;
/// rows are interpolated linearly between band centres and follow the chain's trend (a
/// straight line fit) beyond its ends, since a tilted or curled page makes the gutter slant.
#[allow(clippy::cast_possible_truncation)] // pixel coordinates
fn gap_path(
    chain: &[Run],
    extra: &[Run],
    band_height: i32,
    height: i32,
    drift: i32,
) -> Vec<(i32, i32)> {
    let centre_of =
        |band: usize| i32::try_from(band).unwrap_or(i32::MAX) * band_height + band_height / 2;
    let mut points: Vec<(i32, Run)> = chain
        .iter()
        .map(|run| (centre_of(run.band), *run))
        .collect();
    let centres: Vec<(i32, i32)> = points.iter().map(|(y, run)| (*y, run.centre())).collect();
    let (a, b) = fit(&centres);
    let trend = |y: i32| b.mul_add(y as f32, a).round() as i32;
    let mut bands: Vec<usize> = extra.iter().map(|run| run.band).collect();
    bands.dedup();
    for band in bands {
        if chain.iter().any(|run| run.band == band) {
            continue;
        }
        let y = centre_of(band);
        let expected = trend(y);
        let best = extra
            .iter()
            .filter(|run| {
                run.band == band && run.left - drift <= expected && expected <= run.right + drift
            })
            .min_by_key(|run| (run.centre() - expected).abs());
        if let Some(run) = best {
            points.push((y, *run));
        }
    }
    points.sort_unstable_by_key(|(y, _)| *y);
    let Some(&(first_y, first)) = points.first() else {
        return vec![(0, 0); usize::try_from(height).unwrap_or(0)];
    };
    let &(last_y, last) = points.last().unwrap_or(&(first_y, first));
    (0..height)
        .map(|y| {
            if y <= first_y {
                let shift = trend(y) - trend(first_y);
                return (first.left + shift, first.right + shift);
            }
            if y >= last_y {
                let shift = trend(y) - trend(last_y);
                return (last.left + shift, last.right + shift);
            }
            let index = points
                .iter()
                .position(|(py, _)| *py >= y)
                .unwrap_or(0)
                .max(1);
            let ((y0, r0), (y1, r1)) = (points[index - 1], points[index]);
            let t = (y - y0) as f32 / (y1 - y0).max(1) as f32;
            let lerp = |x0: i32, x1: i32| ((x1 - x0) as f32 * t).round() as i32 + x0;
            (lerp(r0.left, r1.left), lerp(r0.right, r1.right))
        })
        .collect()
}

/// Whether most bands of a column's words (`side`) reach the image's outer edge (left
/// when `outer_left`): its lines are cut by the image edge.
#[allow(clippy::cast_possible_truncation)] // pixel distances
fn is_cut_off(
    side: &[&&OcrWord],
    outer_left: bool,
    bands: usize,
    band_height: i32,
    width: i32,
) -> bool {
    let edge = (width as f32 * EDGE_FRACTION).round() as i32;
    let mut touching = 0;
    let mut counted = 0;
    for band in 0..bands {
        let in_band = side
            .iter()
            .filter(|word| usize::try_from(centre_y(word) / band_height).is_ok_and(|b| b == band));
        let outer = if outer_left {
            in_band.map(|word| word.bbox.left).min()
        } else {
            in_band.map(|word| word.bbox.right).max()
        };
        if let Some(outer) = outer {
            counted += 1;
            touching += usize::from(if outer_left {
                outer <= edge
            } else {
                outer >= width - edge
            });
        }
    }
    counted > 0 && touching as f32 >= CUT_BANDS_FRACTION * counted as f32
}

/// Finds a vertical gap separating two text columns in a first-pass reading of a
/// `width` x `height` image, and decides which columns to read: a narrow column
/// ([`NEIGHBOUR_STRIP_WIDTH`]) whose lines mostly touch the outer image edge is a cut-off
/// strip of the neighbouring page and is dropped.
#[must_use]
pub fn find_split(lines: &[OcrLine], width: u32, height: u32) -> Option<ColumnSplit> {
    let (Ok(width), Ok(height)) = (i32::try_from(width), i32::try_from(height)) else {
        return None;
    };
    let words: Vec<&OcrWord> = lines
        .iter()
        .flat_map(|line| &line.words)
        .filter(|word| {
            word.confidence >= MIN_WORD_CONFIDENCE
                && word.bbox.height() > 0
                && word.text.chars().any(char::is_alphanumeric)
        })
        .collect();
    if words.len() < 2 * MIN_COLUMN_WORDS {
        return None;
    }
    let word_height = median(
        &mut words
            .iter()
            .map(|word| word.bbox.height() as f32)
            .collect::<Vec<_>>(),
    )?;
    #[allow(clippy::cast_possible_truncation)] // pixel distances
    let (band_height, min_gap, drift) = (
        ((word_height * BAND_HEIGHTS).round() as i32).max(1),
        ((word_height * MIN_GAP_HEIGHTS).round() as i32).max(2),
        (word_height * MAX_DRIFT_HEIGHTS).round() as i32,
    );
    let bands = usize::try_from((height + band_height - 1) / band_height).ok()?;
    let mut per_band: Vec<Vec<&OcrWord>> = vec![Vec::new(); bands];
    for word in &words {
        if let Ok(band) = usize::try_from(centre_y(word).clamp(0, height - 1) / band_height) {
            per_band[band].push(word);
        }
    }
    let text_bands = per_band.iter().filter(|band| !band.is_empty()).count();
    #[allow(clippy::cast_possible_truncation)] // pixel distances
    let narrow = ((word_height * NARROW_GAP_HEIGHTS).round() as i32).max(2);
    let narrow_runs: Vec<Run> = per_band
        .iter()
        .enumerate()
        .flat_map(|(band, words)| band_runs(band, words, width, narrow))
        .collect();
    let runs: Vec<Run> = narrow_runs
        .iter()
        .copied()
        .filter(|run| run.right - run.left >= min_gap)
        .collect();
    let chain = longest_chain(&runs, drift);
    #[allow(clippy::cast_precision_loss)] // band counts are small
    if chain.len() < MIN_CHAIN_BANDS
        || (chain.len() as f32) < MIN_CHAIN_FRACTION * text_bands as f32
    {
        return None;
    }
    let gap = gap_path(&chain, &narrow_runs, band_height, height, drift);
    let at = |y: i32| {
        let (left, right) = gap[usize::try_from(y.clamp(0, height - 1)).unwrap_or(0)];
        i32::midpoint(left, right)
    };
    let (left, right): (Vec<&&OcrWord>, Vec<&&OcrWord>) = words
        .iter()
        .partition(|word| word.bbox.right <= at(centre_y(word)));
    let right: Vec<&&OcrWord> = right
        .into_iter()
        .filter(|word| word.bbox.left >= at(centre_y(word)))
        .collect();
    if left.len() < MIN_COLUMN_WORDS || right.len() < MIN_COLUMN_WORDS {
        return None;
    }
    let mean_gap = gap
        .iter()
        .map(|(left, right)| (left + right) as f32 / 2.0)
        .sum::<f32>()
        / gap.len().max(1) as f32;
    let cut = |side: &[&&OcrWord], outer_left: bool| {
        is_cut_off(side, outer_left, bands, band_height, width)
    };
    let left_strip = mean_gap < NEIGHBOUR_STRIP_WIDTH * width as f32 && cut(&left, true);
    let right_strip = mean_gap > (1.0 - NEIGHBOUR_STRIP_WIDTH) * width as f32 && cut(&right, false);
    #[allow(clippy::cast_possible_truncation)] // pixel distances
    let margin = (word_height * MASK_MARGIN_HEIGHTS).round() as i32;
    let split = ColumnSplit {
        gap,
        margin,
        keep_left: !left_strip,
        keep_right: !right_strip || left_strip,
    };
    log::debug!(
        "ocr.columns gap_x={mean_gap:.0} bands={}/{text_bands} left_words={} right_words={} keep_left={} keep_right={}",
        chain.len(),
        left.len(),
        right.len(),
        split.keep_left,
        split.keep_right
    );
    Some(split)
}

/// The first reading's lines cut at `split`'s gap, without re-reading: each line's words
/// left and right of the gap (by word centre) become separate lines, the dropped column's
/// words are removed, and the kept columns follow each other (left column first).
#[must_use]
pub fn partition(lines: Vec<OcrLine>, split: &ColumnSplit) -> Vec<OcrLine> {
    let centre_at = |y: i32| {
        let index = usize::try_from(y.max(0))
            .unwrap_or(0)
            .min(split.gap.len().saturating_sub(1));
        split
            .gap
            .get(index)
            .map_or(0, |(left, right)| i32::midpoint(*left, *right))
    };
    let mut left_lines = Vec::new();
    let mut right_lines = Vec::new();
    for line in lines {
        let (left, right): (Vec<OcrWord>, Vec<OcrWord>) =
            line.words.iter().cloned().partition(|word| {
                i32::midpoint(word.bbox.left, word.bbox.right) < centre_at(centre_y(word))
            });
        for (words, keep, out) in [
            (left, split.keep_left, &mut left_lines),
            (right, split.keep_right, &mut right_lines),
        ] {
            if !keep || words.is_empty() {
                continue;
            }
            let bbox = words
                .iter()
                .skip(1)
                .fold(words[0].bbox, |acc, word| acc.union(&word.bbox));
            #[allow(clippy::cast_precision_loss)] // word counts are small
            let confidence =
                words.iter().map(|word| word.confidence).sum::<f32>() / words.len() as f32;
            out.push(OcrLine {
                words,
                confidence,
                bbox,
                ..line.clone()
            });
        }
    }
    left_lines.extend(right_lines);
    left_lines
}

/// A copy of `image` with the column on the other side of `split`'s gap painted in paper
/// colour (each row's upper-quartile brightness of the kept side, smoothed over nearby
/// rows): `keep_left` keeps the column left of the gap.
#[must_use]
pub fn mask(image: &GrayImage, split: &ColumnSplit, keep_left: bool) -> GrayImage {
    let width = image.width as usize;
    let height = image.height as usize;
    let mut data = image.data.clone();
    let bounds = |y: usize| {
        let (left, right) = split.gap.get(y).copied().unwrap_or((0, 0));
        let to = |x: i32| usize::try_from(x.max(0)).unwrap_or(0).min(width);
        if keep_left {
            let start = to(left + split.margin.max((right - left) / 3));
            (0..start, start..width)
        } else {
            let end = to(right - split.margin.max((right - left) / 3));
            (end..width, 0..end)
        }
    };
    let paper: Vec<f32> = data
        .chunks(width.max(1))
        .take(height)
        .enumerate()
        .map(|(y, row)| {
            let (kept, _) = bounds(y);
            let mut histogram = [0_u32; 256];
            for &value in &row[kept.clone()] {
                histogram[usize::from(value)] += 1;
            }
            let quartile = u32::try_from(kept.len() * 3 / 4).unwrap_or(u32::MAX);
            let mut seen = 0;
            for (value, count) in histogram.iter().enumerate() {
                seen += count;
                if seen > quartile {
                    return value as f32;
                }
            }
            255.0
        })
        .collect();
    for (y, row) in data.chunks_mut(width.max(1)).take(height).enumerate() {
        let window = &paper
            [y.saturating_sub(PAPER_SMOOTHING_ROWS)..(y + PAPER_SMOOTHING_ROWS + 1).min(height)];
        let value = window.iter().sum::<f32>() / window.len().max(1) as f32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // 0..=255
        let value = value.round().clamp(0.0, 255.0) as u8;
        let (_, painted) = bounds(y);
        row[painted].fill(value);
    }
    GrayImage::new(image.width, image.height, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::*;

    /// A main column (`LEFT..`) plus a strip of the neighbouring page at `0..strip_right`,
    /// woven into the same lines like single-column segmentation does.
    fn woven(strip_right: i32) -> Vec<OcrLine> {
        body(30, BODY_TOP, 92.0)
            .into_iter()
            .enumerate()
            .map(|(index, mut line)| {
                let top = line.bbox.top;
                let strip = text_line(&["ristian", "form", "of"], 0, top, 90.0);
                let shift = 120 + i32::try_from(index % 3).unwrap() * 4;
                let mut words: Vec<OcrWord> = strip
                    .words
                    .into_iter()
                    .filter(|word| word.bbox.right <= strip_right)
                    .collect();
                for word in &mut line.words {
                    word.bbox.left += shift;
                    word.bbox.right += shift;
                }
                words.extend(line.words);
                line.words = words;
                line
            })
            .collect()
    }

    #[test]
    fn neighbour_strip_is_found_and_dropped() {
        let lines = woven(300);
        let split = find_split(&lines, WIDTH, HEIGHT).expect("a column gap");
        assert!(!split.keep_left && split.keep_right, "{split:?}");
        let (left, right) = split.gap[usize::try_from(BODY_TOP + 5 * PITCH).unwrap()];
        assert!(
            left >= 250 && right <= LEFT + 130 && right - left > 50,
            "gap {left}..{right}"
        );
    }

    #[test]
    fn single_column_page_has_no_split() {
        assert_eq!(find_split(&body(30, BODY_TOP, 92.0), WIDTH, HEIGHT), None);
    }

    #[test]
    fn masking_paints_the_other_side() {
        let mut image = GrayImage::filled(10, 2, 200);
        image.data[0] = 0;
        image.data[9] = 0;
        let split = ColumnSplit {
            gap: vec![(4, 6); 2],
            margin: 1,
            keep_left: false,
            keep_right: true,
        };
        let masked = mask(&image, &split, false);
        assert_eq!(masked.data[0], 200);
        assert_eq!(masked.data[9], 0);
    }
}
