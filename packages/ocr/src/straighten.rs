//! Fragmented readings of slanted pages: detection and row straightening.
//!
//! When a page is photographed at an angle the perspective is not fully corrected, its text
//! rows slope, and the slope changes down the page (keystone: rows near the far edge slope
//! less than near the near edge). Tesseract's line finder assumes one skew for the page; with
//! a few degrees of difference a row crosses several line pitches over the page width and is
//! cut into overlapping pieces that read the same words two or three times at shifted
//! positions.
//!
//! [`is_fragmented`] spots that from a reading (words of different lines overlapping on the
//! same spot); [`fit_slopes`] estimates the row slope as a linear function of the height on
//! the page from pairs of words within lines; [`straighten`] resamples the image so rows are
//! horizontal, and [`Straightening::to_page`] maps boxes of the straightened image back.

// Pixel math: coordinates are far below 2^24.
#![allow(clippy::cast_precision_loss)]

use bocr_ocr_models::{BBox, OcrLine, OcrWord, PageOcr};
use bocr_vision_models::GrayImage;

/// Words of different lines overlapping by at least this fraction of the smaller word's
/// area read the same spot twice.
const DUPLICATE_OVERLAP: f32 = 0.4;
/// A reading is fragmented when at least this many words are read twice...
pub const MIN_DUPLICATE_WORDS: usize = 6;
/// ...and they are at least this fraction of the words.
pub const DUPLICATE_FRACTION: f32 = 0.04;
/// Lines taller than this many word heights span several rows.
pub const TALL_LINE_HEIGHTS: f32 = 2.2;
/// Fraction of the lines (with three or more words) that must be tall.
pub const TALL_LINES_FRACTION: f32 = 0.2;
/// Fewest tall lines.
pub const MIN_TALL_LINES: usize = 4;
/// Lines used for the fit span at least this many word heights.
const MIN_PAIR_HEIGHTS: f32 = 3.0;
/// Words this many word heights off the fitted row are dropped from the fit.
pub const OUTLIER_HEIGHTS: f32 = 0.5;
/// Words below this confidence give no slope samples.
const MIN_SAMPLE_CONFIDENCE: f32 = 60.0;
/// Fewest lines for a fit.
const MIN_SAMPLES: usize = 8;

fn area(bbox: &BBox) -> i64 {
    i64::from(bbox.width().max(0)) * i64::from(bbox.height().max(0))
}

fn overlap(a: &BBox, b: &BBox) -> i64 {
    let width = a.right.min(b.right) - a.left.max(b.left);
    let height = a.bottom.min(b.bottom) - a.top.max(b.top);
    if width <= 0 || height <= 0 {
        0
    } else {
        i64::from(width) * i64::from(height)
    }
}

/// Number of words that overlap a word of another line by [`DUPLICATE_OVERLAP`] of the
/// smaller one's area (the same print read twice), and the number of words.
#[must_use]
pub fn duplicate_words(lines: &[OcrLine]) -> (usize, usize) {
    let words: Vec<(usize, &OcrWord)> = lines
        .iter()
        .enumerate()
        .flat_map(|(index, line)| line.words.iter().map(move |word| (index, word)))
        .filter(|(_, word)| word.text.chars().any(char::is_alphanumeric))
        .collect();
    let mut order: Vec<usize> = (0..words.len()).collect();
    order.sort_by_key(|index| words[*index].1.bbox.top);
    let mut duplicate = vec![false; words.len()];
    for (position, &i) in order.iter().enumerate() {
        let a = &words[i].1.bbox;
        for &j in &order[position + 1..] {
            let b = &words[j].1.bbox;
            if b.top >= a.bottom {
                break;
            }
            if words[i].0 == words[j].0 {
                continue;
            }
            let smaller = area(a).min(area(b)).max(1);
            #[allow(clippy::cast_precision_loss)] // pixel areas
            if overlap(a, b) as f32 >= DUPLICATE_OVERLAP * smaller as f32 {
                duplicate[i] = true;
                duplicate[j] = true;
            }
        }
    }
    (duplicate.iter().filter(|d| **d).count(), words.len())
}

/// Whether a reading is fragmented by slanted rows:
///
/// * at least [`MIN_DUPLICATE_WORDS`] words, and [`DUPLICATE_FRACTION`] of them, read twice
///   by overlapping lines; or
/// * at least [`TALL_LINES_FRACTION`] of the lines (and [`MIN_TALL_LINES`]) taller than
///   [`TALL_LINE_HEIGHTS`] word heights: each spans several slanted rows; or
/// * rows (fitted with [`fit_slopes`]) drifting by more than a word height across the
///   image width somewhere on the page.
#[must_use]
pub fn is_fragmented(lines: &[OcrLine], width: u32) -> bool {
    let (duplicates, words) = duplicate_words(lines);
    #[allow(clippy::cast_precision_loss)] // word counts
    let fraction = duplicates as f32 / words.max(1) as f32;
    if duplicates >= MIN_DUPLICATE_WORDS && fraction >= DUPLICATE_FRACTION {
        return true;
    }
    let mut heights: Vec<f32> = lines
        .iter()
        .flat_map(|line| &line.words)
        .map(|word| word.bbox.height() as f32)
        .filter(|h| *h > 0.0)
        .collect();
    let Some(height) = median(&mut heights) else {
        return false;
    };
    let multi_word: Vec<&OcrLine> = lines.iter().filter(|line| line.words.len() >= 3).collect();
    let tall = multi_word
        .iter()
        .filter(|line| line.bbox.height() as f32 > TALL_LINE_HEIGHTS * height)
        .count();
    #[allow(clippy::cast_precision_loss)] // line counts
    if tall >= MIN_TALL_LINES && tall as f32 >= TALL_LINES_FRACTION * multi_word.len() as f32 {
        return true;
    }
    let Some(fit) = fit_slopes(lines, width, SIMPLE_TERMS) else {
        return false;
    };
    let rows = lines.iter().map(|line| line.bbox.bottom).max().unwrap_or(0) as f32;
    fit.drift(width as f32, rows) > height
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    Some(values[values.len() / 2])
}

/// Terms of the row-offset polynomial: powers of `dx` (1-3) times powers of `y` (0-2).
/// The first [`SIMPLE_TERMS`] are slope and curvature changing linearly down the page.
const TERMS: [(i32, i32); 9] = [
    (1, 0),
    (1, 1),
    (2, 0),
    (2, 1),
    (1, 2),
    (2, 2),
    (3, 0),
    (3, 1),
    (3, 2),
];
/// Terms of the robust model used on fragmented readings: slope and curvature, each
/// changing linearly down the page.
pub const SIMPLE_TERMS: usize = 4;
/// All terms: the flexible model used to refine an already straightened reading.
pub const ALL_TERMS: usize = 9;

/// How text rows bend on the page.
///
/// The vertical offset of a row at column `x` from where it crosses the pivot column is a polynomial in `dx = x - pivot` (degree 1-3: slope, curvature,
/// a curled corner) whose coefficients change smoothly down the page (degree 2 in `y`:
/// keystone, curl near one edge).
#[derive(Clone, Debug, PartialEq)]
pub struct Straightening {
    /// Coefficients of [`TERMS`] in scaled units (`dx / scale_x`, `y / scale_y`, offsets
    /// in units of `scale_x`).
    pub coefficients: [f32; 9],
    /// Row offsets traced from the image ([`trace_rows`]); replaces the polynomial when set.
    pub traced: Option<std::sync::Arc<TracedRows>>,
    /// Column around which rows are turned (stays in place).
    pub pivot: f32,
    /// Horizontal unit (half the image width).
    pub scale_x: f32,
    /// Vertical unit (the image height).
    pub scale_y: f32,
}

impl Straightening {
    /// Rows with slope `a + b * y` (rise per pixel to the right) in an image `width` x
    /// `height`.
    #[must_use]
    pub fn slanted(a: f32, b: f32, width: f32, height: f32) -> Self {
        let mut coefficients = [0.0; 9];
        coefficients[0] = a;
        coefficients[1] = b * height;
        Self {
            coefficients,
            traced: None,
            pivot: width / 2.0,
            scale_x: width / 2.0,
            scale_y: height,
        }
    }

    /// Vertical offset of the row through `(pivot, y)` at column `x`.
    #[must_use]
    pub fn offset(&self, x: f32, y: f32) -> f32 {
        if let Some(traced) = &self.traced {
            return traced.offset(x, y);
        }
        let (u, v) = ((x - self.pivot) / self.scale_x, y / self.scale_y);
        let value: f32 = TERMS
            .iter()
            .zip(self.coefficients)
            .map(|((i, j), c)| c * u.powi(*i) * v.powi(*j))
            .sum();
        value * self.scale_x
    }

    /// Largest offset of a row from level within a `width` x `height` image (sampled on a
    /// grid).
    #[must_use]
    pub fn drift(&self, width: f32, height: f32) -> f32 {
        let mut largest = 0.0_f32;
        for i in 0..=4 {
            for j in 0..=4 {
                let (x, y) = (width * i as f32 / 4.0, height * j as f32 / 4.0);
                largest = largest.max(self.offset(x, y).abs());
            }
        }
        largest
    }

    /// How far rows bend away from one common skew within a `width` x `height` image: the
    /// largest offset left after removing the best single slope (least squares over a grid).
    /// Tesseract corrects a uniform skew itself; a changing slope or a curve is what makes it
    /// read rows in pieces.
    #[must_use]
    pub fn bend(&self, width: f32, height: f32) -> f32 {
        let mut samples = Vec::with_capacity(81);
        for i in 0..=8 {
            for j in 0..=8 {
                let (x, y) = (width * i as f32 / 8.0, height * j as f32 / 8.0);
                samples.push((x - self.pivot, self.offset(x, y)));
            }
        }
        let (moment, energy) = samples
            .iter()
            .fold((0.0_f32, 0.0_f32), |(m, e), (dx, off)| {
                (dx.mul_add(*off, m), dx.mul_add(*dx, e))
            });
        let skew = if energy > 0.0 { moment / energy } else { 0.0 };
        samples
            .iter()
            .map(|(dx, off)| (off - skew * dx).abs())
            .fold(0.0, f32::max)
    }

    /// Offsets of row `y` at columns `0..width` (as [`Self::offset`], computed once per row).
    #[must_use]
    pub fn row_offsets(&self, y: f32, width: usize) -> Vec<f32> {
        let Some(traced) = &self.traced else {
            return (0..width).map(|x| self.offset(x as f32, y)).collect();
        };
        // Offsets at the strip centres for this row, then linear across columns.
        let at_centres: Vec<f32> = traced
            .centres
            .iter()
            .map(|x| traced.offset(*x, y))
            .collect();
        let mut segment = 0;
        (0..width)
            .map(|x| {
                let x = x as f32;
                while segment + 2 < traced.centres.len() && x >= traced.centres[segment + 1] {
                    segment += 1;
                }
                if traced.centres.len() < 2 {
                    return at_centres.first().copied().unwrap_or(0.0);
                }
                let (left, right) = (traced.centres[segment], traced.centres[segment + 1]);
                let along = (x - left) / (right - left).max(1.0);
                (at_centres[segment + 1] - at_centres[segment]).mul_add(along, at_centres[segment])
            })
            .collect()
    }

    /// Source row (page image) of straightened pixel `(x, y)`.
    #[must_use]
    pub fn source_y(&self, x: f32, y: f32) -> f32 {
        y + self.offset(x, y)
    }

    /// A box of the straightened image in page-image pixels (bounding box of its mapped
    /// corners).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // pixel coordinates
    pub fn to_page(&self, bbox: BBox) -> BBox {
        let (left, right) = (bbox.left as f32, bbox.right as f32);
        let (top, bottom) = (bbox.top as f32, bbox.bottom as f32);
        let ys = [
            self.source_y(left, top),
            self.source_y(right, top),
            self.source_y(left, bottom),
            self.source_y(right, bottom),
        ];
        let low = ys.iter().copied().fold(f32::INFINITY, f32::min);
        let high = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        BBox {
            left: bbox.left,
            right: bbox.right,
            top: low.floor() as i32,
            bottom: high.ceil() as i32,
        }
    }
}

impl Straightening {
    /// A page-image box in the levelled frame (rows horizontal): bounding box of its
    /// corners moved by `-slope * (x - pivot)`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // pixel coordinates
    pub fn to_level(&self, bbox: BBox) -> BBox {
        let level = |x: i32, y: i32| {
            let (x, y) = (x as f32, y as f32);
            y - self.offset(x, y)
        };
        let ys = [
            level(bbox.left, bbox.top),
            level(bbox.right, bbox.top),
            level(bbox.left, bbox.bottom),
            level(bbox.right, bbox.bottom),
        ];
        BBox {
            left: bbox.left,
            right: bbox.right,
            top: ys.iter().copied().fold(f32::INFINITY, f32::min).floor() as i32,
            bottom: ys.iter().copied().fold(f32::NEG_INFINITY, f32::max).ceil() as i32,
        }
    }
}

/// Rows drifting by more than this many word heights across the page are levelled for
/// layout analysis (see [`level`]).
pub const LEVEL_DRIFT_HEIGHTS: f32 = 0.5;

/// The reading (and occluders) in a levelled frame when its rows slope: every word box is
/// moved so the rows fitted by [`fit_slopes`] are horizontal, and line boxes are the union
/// of their words. `None` when the rows drift by less than [`LEVEL_DRIFT_HEIGHTS`] word
/// heights across the page (layout analysis works on the boxes as they are).
#[must_use]
pub fn level(ocr: &PageOcr, occluded: &[BBox]) -> Option<(PageOcr, Vec<BBox>)> {
    let fit = fit_slopes(&ocr.lines, ocr.width, SIMPLE_TERMS)?;
    let mut heights: Vec<f32> = ocr
        .lines
        .iter()
        .flat_map(|line| &line.words)
        .map(|word| word.bbox.height() as f32)
        .filter(|h| *h > 0.0)
        .collect();
    let height = median(&mut heights)?;
    if fit.drift(ocr.width as f32, ocr.height as f32) <= LEVEL_DRIFT_HEIGHTS * height {
        return None;
    }
    let mut levelled = ocr.clone();
    for line in &mut levelled.lines {
        for word in &mut line.words {
            word.bbox = fit.to_level(word.bbox);
        }
        if let Some(first) = line.words.first() {
            line.bbox = line
                .words
                .iter()
                .skip(1)
                .fold(first.bbox, |acc, word| acc.union(&word.bbox));
        }
    }
    let occluded = occluded.iter().map(|bbox| fit.to_level(*bbox)).collect();
    Some((levelled, occluded))
}

/// Fits how rows bend ([`Straightening`]) from the word positions within each line: per
/// line, the word centres' offsets from the line's mean are explained by the polynomial
/// terms (least squares over confident words of typical height, a little ridge
/// regularization). Words more than [`OUTLIER_HEIGHTS`] word heights off the fit (a
/// fragmented line mixing two rows) are dropped and the fit repeated. `None` with fewer
/// than [`MIN_SAMPLES`] lines.
#[must_use]
pub fn fit_slopes(lines: &[OcrLine], width: u32, terms: usize) -> Option<Straightening> {
    let terms = terms.clamp(1, ALL_TERMS);
    let mut heights: Vec<f32> = lines
        .iter()
        .flat_map(|line| &line.words)
        .map(|word| word.bbox.height() as f32)
        .filter(|h| *h > 0.0)
        .collect();
    let height = median(&mut heights)?;
    let page_height = lines.iter().map(|line| line.bbox.bottom).max()? as f32;
    let mut fit = Straightening::slanted(0.0, 0.0, width as f32, page_height.max(1.0));
    let sound = |word: &&OcrWord| {
        word.confidence >= MIN_SAMPLE_CONFIDENCE
            && (word.bbox.height() as f32 - height).abs() <= 0.35 * height
    };
    // Per line: (x, y, kept) of each sound word.
    let mut groups: Vec<Vec<(f32, f32, bool)>> = lines
        .iter()
        .filter_map(|line| {
            let words: Vec<(f32, f32, bool)> = line
                .words
                .iter()
                .filter(sound)
                .map(|w| {
                    (
                        (w.bbox.left + w.bbox.right) as f32 / 2.0,
                        (w.bbox.top + w.bbox.bottom) as f32 / 2.0,
                        true,
                    )
                })
                .collect();
            let span = words.iter().map(|w| w.0).fold(f32::NEG_INFINITY, f32::max)
                - words.iter().map(|w| w.0).fold(f32::INFINITY, f32::min);
            (words.len() >= 2 && span >= MIN_PAIR_HEIGHTS * height).then_some(words)
        })
        .collect();
    if groups.len() < MIN_SAMPLES {
        return None;
    }
    let features = |fit: &Straightening, x: f32, y: f32| -> Vec<f64> {
        let (u, v) = ((x - fit.pivot) / fit.scale_x, y / fit.scale_y);
        TERMS[..terms]
            .iter()
            .map(|(i, j)| f64::from(u.powi(*i) * v.powi(*j)))
            .collect()
    };
    for round in 0..3 {
        let mut normal = vec![vec![0.0_f64; terms + 1]; terms];
        let mut used = 0;
        for words in &groups {
            let kept: Vec<&(f32, f32, bool)> = words.iter().filter(|w| w.2).collect();
            if kept.len() < 2 {
                continue;
            }
            used += 1;
            let n = kept.len() as f64;
            // Each word's features at the line's mean row, minus the line's mean features.
            let row = kept.iter().map(|w| w.1).sum::<f32>() / kept.len() as f32;
            let rows: Vec<Vec<f64>> = kept.iter().map(|w| features(&fit, w.0, row)).collect();
            let mut mean = vec![0.0_f64; terms];
            for f in &rows {
                for (m, value) in mean.iter_mut().zip(f) {
                    *m += value / n;
                }
            }
            let mean_y = kept.iter().map(|w| f64::from(w.1)).sum::<f64>() / n;
            for (w, f) in kept.iter().zip(&rows) {
                let centred: Vec<f64> = f.iter().zip(&mean).map(|(a, b)| a - b).collect();
                let target = (f64::from(w.1) - mean_y) / f64::from(fit.scale_x);
                for (i, row) in normal.iter_mut().enumerate() {
                    for (j, cell) in row.iter_mut().enumerate().take(terms) {
                        *cell = centred[i].mul_add(centred[j], *cell);
                    }
                    row[terms] = centred[i].mul_add(target, row[terms]);
                }
            }
        }
        if used < MIN_SAMPLES {
            return None;
        }
        // Ridge relative to the system's scale: keeps the fit solvable and tame where few
        // lines constrain a term, without biasing well-constrained ones.
        let trace = (0..terms).map(|i| normal[i][i]).sum::<f64>() / terms as f64;
        for (i, row) in normal.iter_mut().enumerate() {
            row[i] = 1e-6_f64.mul_add(trace.max(1e-12), row[i]);
        }
        let solution = solve(normal)?;
        fit.coefficients = [0.0; 9];
        fit.coefficients[..terms].copy_from_slice(&solution);
        if round < 2 {
            reject_outliers(&mut groups, &fit, height);
        }
    }
    Some(fit)
}

/// Marks words more than [`OUTLIER_HEIGHTS`] word heights off `fit` (relative to their
/// line) as not kept: rows mixed by a fragmented line.
fn reject_outliers(groups: &mut [Vec<(f32, f32, bool)>], fit: &Straightening, height: f32) {
    for words in groups {
        let kept: Vec<(f32, f32)> = words.iter().filter(|w| w.2).map(|w| (w.0, w.1)).collect();
        if kept.len() < 2 {
            continue;
        }
        let n = kept.len() as f32;
        let row = kept.iter().map(|w| w.1).sum::<f32>() / n;
        let mean_residual = kept
            .iter()
            .map(|(x, y)| y - fit.offset(*x, row))
            .sum::<f32>()
            / n;
        for w in words.iter_mut() {
            let residual = w.1 - fit.offset(w.0, row) - mean_residual;
            w.2 = residual.abs() <= OUTLIER_HEIGHTS * height;
        }
    }
}

/// Gaussian elimination with partial pivoting of an n x n system (augmented matrix).
fn solve(mut m: Vec<Vec<f64>>) -> Option<Vec<f32>> {
    let n = m.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|a, b| m[*a][col].abs().total_cmp(&m[*b][col].abs()))?;
        if m[pivot][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        let pivot_row = m[col].clone();
        for (index, row) in m.iter_mut().enumerate() {
            if index != col {
                let factor = row[col] / pivot_row[col];
                for (cell, value) in row.iter_mut().zip(&pivot_row).skip(col) {
                    *cell = factor.mul_add(-value, *cell);
                }
            }
        }
    }
    #[allow(clippy::cast_possible_truncation)] // small coefficients
    Some((0..n).map(|i| (m[i][n] / m[i][i]) as f32).collect())
}

/// Text rows traced across the image: for rows `y = j * step` at the middle strip, the
/// vertical offset of the same row at each strip centre.
#[derive(Clone, Debug, PartialEq)]
pub struct TracedRows {
    /// Text line pitch measured on the image (pixels).
    pub pitch: f32,
    /// Rows between traced rows.
    pub step: f32,
    /// Strip centres (columns), left to right.
    pub centres: Vec<f32>,
    /// `offsets[j][k]`: offset at strip `k` of the row through the middle strip at `j * step`.
    pub offsets: Vec<Vec<f32>>,
}

impl TracedRows {
    /// Offset at `(x, y)`: linear between strip centres (extrapolated beyond the outer
    /// ones) and between traced rows.
    #[must_use]
    pub fn offset(&self, x: f32, y: f32) -> f32 {
        let last = self.offsets.len().saturating_sub(1);
        let position = (y / self.step).clamp(0.0, last as f32);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // clamped index
        let below = position.floor() as usize;
        let above = (below + 1).min(last);
        let fraction = position - below as f32;
        let at = |row: &[f32]| {
            let strips = self.centres.len();
            if strips < 2 {
                return row.first().copied().unwrap_or(0.0);
            }
            let segment = self
                .centres
                .windows(2)
                .position(|pair| x < pair[1])
                .unwrap_or(strips - 2);
            let (left, right) = (self.centres[segment], self.centres[segment + 1]);
            let along = (x - left) / (right - left).max(1.0);
            (row[segment + 1] - row[segment]).mul_add(along, row[segment])
        };
        self.offsets.get(below).map_or(0.0, |lower| {
            let low = at(lower);
            let high = self.offsets.get(above).map_or(low, |upper| at(upper));
            (high - low).mul_add(fraction, low)
        })
    }
}

/// Fewest columns per strip when tracing rows.
const STRIP_WIDTH: usize = 80;
/// Strip pairs matching in fewer than this fraction of their windows are not bent across.
const MIN_MATCHED_WINDOWS: f32 = 0.4;
/// Lowest normalized correlation of two strips' profiles for a measured shift.
const MIN_CORRELATION: f32 = 0.4;

/// Mean darkness (255 - value) of each row of the columns `left..right`, lightly smoothed
/// and with its local mean (over about a fiftieth of the image height each side) removed.
fn profile(image: &GrayImage, left: usize, right: usize) -> Vec<f32> {
    let width = image.width as usize;
    let rows: Vec<f32> = image
        .data
        .chunks(width.max(1))
        .map(|row| {
            row[left..right]
                .iter()
                .map(|v| 255.0 - f32::from(*v))
                .sum::<f32>()
                / (right - left).max(1) as f32
        })
        .collect();
    // Light smoothing, then the local mean removed (shading, a hand, page edges): what is
    // left is the line pattern.
    let mean_over = |values: &[f32], radius: usize| -> Vec<f32> {
        let mut prefix = vec![0.0_f64; values.len() + 1];
        for (i, v) in values.iter().enumerate() {
            prefix[i + 1] = prefix[i] + f64::from(*v);
        }
        (0..values.len())
            .map(|y| {
                let (a, b) = (y.saturating_sub(radius), (y + radius + 1).min(values.len()));
                #[allow(clippy::cast_possible_truncation)] // darkness values
                let mean = ((prefix[b] - prefix[a]) / (b - a) as f64) as f32;
                mean
            })
            .collect()
    };
    let smooth = mean_over(&rows, 1);
    let background = mean_over(&smooth, (rows.len() / 50).max(15));
    smooth.iter().zip(&background).map(|(v, b)| v - b).collect()
}

/// Text line pitch (pixels) from the autocorrelation of a darkness profile.
fn line_pitch(profile: &[f32]) -> Option<f32> {
    let n = profile.len();
    let mean = profile.iter().sum::<f32>() / n.max(1) as f32;
    let centred: Vec<f32> = profile.iter().map(|v| v - mean).collect();
    let energy: f32 = centred.iter().map(|v| v * v).sum();
    if energy <= 0.0 {
        return None;
    }
    let correlation = |lag: usize| {
        centred[..n - lag]
            .iter()
            .zip(&centred[lag..])
            .map(|(a, b)| a * b)
            .sum::<f32>()
            / energy
    };
    // First local maximum after the correlation dips below zero.
    let lags: Vec<f32> = (0..(n / 4).min(400)).map(correlation).collect();
    let dip = lags.iter().position(|c| *c < 0.0)?;
    let (lag, value) = lags
        .iter()
        .enumerate()
        .skip(dip)
        .take_while(|(lag, _)| *lag < dip * 4)
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    (*value > 0.1).then_some(lag as f32)
}

/// Best vertical shift (sub-pixel) of profile `b` against `a` around row `centre`
/// (window `half` rows each side, shifts up to `reach`), with its normalized correlation.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]
fn best_shift(a: &[f32], b: &[f32], centre: usize, half: usize, reach: usize) -> (f32, f32) {
    let n = a.len() as isize;
    let window = (centre.saturating_sub(half), (centre + half).min(a.len()));
    let slice = |p: &[f32], shift: isize| -> Option<Vec<f32>> {
        let start = window.0 as isize + shift;
        let end = window.1 as isize + shift;
        (start >= 0 && end <= n).then(|| p[start as usize..end as usize].to_vec())
    };
    let normalize = |values: Vec<f32>| {
        let mean = values.iter().sum::<f32>() / values.len().max(1) as f32;
        let centred: Vec<f32> = values.iter().map(|v| v - mean).collect();
        let norm = centred.iter().map(|v| v * v).sum::<f32>().sqrt();
        (centred, norm)
    };
    let Some((reference, norm_a)) = slice(a, 0).map(normalize) else {
        return (0.0, 0.0);
    };
    if norm_a <= 1e-3 {
        return (0.0, 0.0);
    }
    let scores: Vec<(isize, f32)> = (-(reach as isize)..=reach as isize)
        .filter_map(|shift| {
            let (other, norm_b) = normalize(slice(b, shift)?);
            (norm_b > 1e-3).then(|| {
                let dot: f32 = reference.iter().zip(&other).map(|(x, y)| x * y).sum();
                (shift, dot / (norm_a * norm_b))
            })
        })
        .collect();
    let Some(best) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
    else {
        return (0.0, 0.0);
    };
    let (index, (shift, score)) = (best.0, *best.1);
    // Parabola through the peak and its neighbours for a sub-pixel shift.
    let refine = match (
        index.checked_sub(1).map(|i| scores[i].1),
        scores.get(index + 1),
    ) {
        (Some(left), Some(&(_, right))) => {
            let denominator = 2.0_f32.mul_add(-score, left) + right;
            if denominator.abs() > 1e-6 {
                (0.5 * (left - right) / denominator).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        }
        _ => 0.0,
    };
    (shift as f32 + refine, score)
}

/// Traces text rows across `image` from its pixels, without OCR.
///
/// The image is cut into
/// vertical strips (at least [`STRIP_WIDTH`] columns), each strip's darkness profile down
/// the page is compared with its neighbour's in windows of a few lines (normalized
/// correlation, shifts up to 0.45 line pitch so neighbouring rows cannot be confused), and
/// each row is followed from the middle strip outwards. Windows without a clear match
/// (margins, a hand) take the shift of the nearest matched window of the same strip pair.
/// `None` without a measurable line pitch.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // pixel math
pub fn trace_rows(image: &GrayImage) -> Option<Straightening> {
    let (width, height) = (image.width as usize, image.height as usize);
    let strips = (width / STRIP_WIDTH).clamp(3, 24);
    let strip_width = width / strips;
    let profiles: Vec<Vec<f32>> = (0..strips)
        .map(|k| profile(image, k * strip_width, ((k + 1) * strip_width).min(width)))
        .collect();
    let middle = strips / 2;
    let pitch = line_pitch(&profiles[middle])
        .or_else(|| line_pitch(&profiles[middle.saturating_sub(1)]))?;
    let reach = ((pitch * 0.45) as usize).max(2);
    let half = ((pitch * 2.0) as usize).max(8);
    let step = (pitch as usize).max(4);
    // shifts[k][w]: shift from strip k to k + 1 at window centre w * step.
    let centres_y: Vec<usize> = (0..height).step_by(step).collect();
    let mut shifts: Vec<Vec<f32>> = Vec::with_capacity(strips - 1);
    for k in 0..strips - 1 {
        let measured: Vec<Option<f32>> = centres_y
            .iter()
            .map(|&centre| {
                let (shift, score) =
                    best_shift(&profiles[k], &profiles[k + 1], centre, half, reach);
                (score >= MIN_CORRELATION).then_some(shift)
            })
            .collect();
        // A pair that rarely matches (a gutter, a neighbouring page's strip, a hand) says
        // nothing about how rows bend: no shift across it.
        let matched = measured.iter().filter(|m| m.is_some()).count();
        #[allow(clippy::cast_precision_loss)] // window counts
        if (matched as f32) < MIN_MATCHED_WINDOWS * measured.len() as f32 {
            shifts.push(vec![0.0; measured.len()]);
            continue;
        }
        let filled: Vec<f32> = (0..measured.len())
            .map(|w| {
                measured[w].unwrap_or_else(|| {
                    (1..measured.len())
                        .find_map(|d| {
                            w.checked_sub(d)
                                .and_then(|i| measured[i])
                                .or_else(|| measured.get(w + d).copied().flatten())
                        })
                        .unwrap_or(0.0)
                })
            })
            .collect();
        shifts.push(filled);
    }
    let shift_at = |k: usize, y: f32| {
        let row = &shifts[k];
        let position = (y / step as f32).clamp(0.0, (row.len() - 1) as f32);
        let w0 = position.floor() as usize;
        let w1 = (w0 + 1).min(row.len() - 1);
        (row[w1] - row[w0]).mul_add(position - w0 as f32, row[w0])
    };
    let row_step = 4.0_f32;
    let rows = (height as f32 / row_step).ceil() as usize + 1;
    let offsets: Vec<Vec<f32>> = (0..rows)
        .map(|j| {
            let y = j as f32 * row_step;
            let mut positions = vec![y; strips];
            for k in middle..strips - 1 {
                positions[k + 1] = positions[k] + shift_at(k, positions[k]);
            }
            for k in (0..middle).rev() {
                positions[k] = positions[k + 1] - shift_at(k, positions[k + 1]);
            }
            positions.iter().map(|p| p - y).collect()
        })
        .collect();
    let centres: Vec<f32> = (0..strips)
        .map(|k| (k as f32 + 0.5) * strip_width as f32)
        .collect();
    let mut fit = Straightening::slanted(0.0, 0.0, width as f32, height as f32);
    fit.pivot = centres[middle];
    fit.traced = Some(std::sync::Arc::new(TracedRows {
        pitch,
        step: row_step,
        centres,
        offsets,
    }));
    Some(fit)
}

/// `image` resampled so the rows described by `fit` become horizontal (each column shifted
/// vertically by the row slope times its distance from the pivot; linear interpolation;
/// pixels from outside the image are white).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // pixel math
pub fn straighten(image: &GrayImage, fit: &Straightening) -> GrayImage {
    let (width, height) = (image.width as usize, image.height as usize);
    let mut data = vec![255_u8; width * height];
    for y in 0..height {
        let offsets = fit.row_offsets(y as f32, width);
        for (x, offset) in offsets.iter().enumerate() {
            let source = y as f32 + offset;
            if source < 0.0 || source > (height - 1) as f32 {
                continue;
            }
            let y0 = source.floor() as usize;
            let y1 = (y0 + 1).min(height - 1);
            let t = source - y0 as f32;
            let value = f32::from(image.data[y0 * width + x])
                .mul_add(1.0 - t, f32::from(image.data[y1 * width + x]) * t);
            data[y * width + x] = value.round().clamp(0.0, 255.0) as u8;
        }
    }
    GrayImage::new(image.width, image.height, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::*;

    #[test]
    fn duplicates_across_lines_mark_a_fragmented_reading() {
        let clean = body(20, BODY_TOP, 92.0);
        assert!(!is_fragmented(&clean, WIDTH));
        let mut lines = clean;
        // Pieces re-reading the first words of ten lines, shifted a little.
        for index in 0..10 {
            let mut piece = lines[index].clone();
            piece.words.truncate(3);
            for word in &mut piece.words {
                word.bbox.left += 8;
                word.bbox.right += 8;
                word.bbox.top += 6;
                word.bbox.bottom += 6;
            }
            lines.push(piece);
        }
        assert!(is_fragmented(&lines, WIDTH));
    }

    #[test]
    fn slopes_are_fitted_against_the_row() {
        // Rows sloping 0.02 at the top and 0.08 at the bottom.
        let truth = Straightening::slanted(0.02, 0.06 / 2000.0, 1800.0, 2700.0);
        let lines: Vec<OcrLine> = body(30, BODY_TOP, 92.0)
            .into_iter()
            .map(|mut line| {
                for word in &mut line.words {
                    let x = (word.bbox.left + word.bbox.right) as f32 / 2.0;
                    let y = (word.bbox.top + word.bbox.bottom) as f32 / 2.0;
                    #[allow(clippy::cast_possible_truncation)]
                    let shift = truth.offset(x, y).round() as i32;
                    word.bbox.top += shift;
                    word.bbox.bottom += shift;
                }
                line
            })
            .collect();
        let fit = fit_slopes(&lines, WIDTH, SIMPLE_TERMS).expect("a fit");
        for y in [400.0, 1200.0, 2000.0] {
            for x in [250.0, 1600.0] {
                assert!(
                    (fit.offset(x, y) - truth.offset(x, y)).abs() < 4.0,
                    "({x}, {y}): {} vs {}",
                    fit.offset(x, y),
                    truth.offset(x, y)
                );
            }
        }
    }

    #[test]
    fn straightening_moves_a_sloped_row_level_and_back() {
        let fit = Straightening::slanted(0.05, 0.0, 100.0, 100.0);
        // A dark sloped row: y = 40 + 0.05 * (x - 50).
        let mut image = GrayImage::filled(100, 100, 255);
        for x in 0..100_i32 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let y = 0.05_f32.mul_add(x as f32 - 50.0, 40.0).round() as usize;
            image.data[y * 100 + usize::try_from(x).unwrap()] = 0;
        }
        let flat = straighten(&image, &fit);
        for x in [5_usize, 50, 95] {
            assert!(flat.data[40 * 100 + x] < 128, "column {x}");
        }
        let back = fit.to_page(BBox {
            left: 90,
            top: 38,
            right: 100,
            bottom: 42,
        });
        assert!(back.top >= 39 && back.bottom <= 45, "{back:?}");
    }
}
