//! Gutter search: splits a paper outline into the framed page and a neighbouring page.

// Pixel math: coordinates are bounded by image dimensions (far below 2^24), so the int/float
// and usize/i32 conversions here cannot lose meaningful precision or wrap. `mul_add` compiles
// to a slow libm call on targets built without FMA, so plain arithmetic is used deliberately.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

use bocr_vision_models::GrayImage;

use crate::imaging::label_components;
use crate::metrics::{ink_half_window, ink_mask};

/// Horizontal bands in which the paper shading is measured (the gutter may be slanted).
const BANDS: usize = 4;
/// Horizontal bands of the text profile (finer, so a slanted gap stays open when sheared).
const TEXT_BANDS: usize = 8;

/// Histogram bins of the per-column paper level (4 luminance levels each).
const BINS: usize = 64;

/// Column statistics of a rectified outline.
pub struct Columns {
    pub w: usize,
    pub h: usize,
    /// Paper level (60th percentile) per column, per horizontal band.
    pub paper: [Vec<f32>; BANDS],
    /// Text-component pixels per column, per horizontal band.
    pub band_text: [Vec<f32>; TEXT_BANDS],
    /// 1 where a pixel belongs to a text-like component.
    pub text_mask: Vec<u8>,
    /// Number of text-like components.
    pub text_count: usize,
}

/// Measures text and paper column profiles of a rectified outline.
pub fn columns(rect: &GrayImage) -> Columns {
    let (w, h) = (rect.width as usize, rect.height as usize);
    let ink = ink_mask(rect, ink_half_window(w, h));
    let labels = label_components(&ink, w, h, true);
    let max_height = ((h as f32 * 0.04) as u32).max(3);
    let max_width = (w as u32 / 4).max(3);
    let is_text: Vec<bool> = labels
        .components
        .iter()
        .map(|c| {
            c.area >= 3
                && c.height() >= 2
                && c.height() <= max_height
                && c.width() <= max_width
                && !c.touches_border(w, h)
        })
        .collect();
    let text_count = is_text.iter().filter(|&&t| t).count();
    let text_mask: Vec<u8> = labels
        .labels
        .iter()
        .map(|&l| u8::from(l != 0 && is_text[l as usize - 1]))
        .collect();
    let mut band_text: [Vec<f32>; TEXT_BANDS] = std::array::from_fn(|_| vec![0f32; w]);
    for (y, row) in text_mask.chunks_exact(w).enumerate() {
        let band = &mut band_text[(y * TEXT_BANDS / h).min(TEXT_BANDS - 1)];
        for (t, &m) in band.iter_mut().zip(row) {
            *t += f32::from(m);
        }
    }
    let mut hist = vec![0u16; w * BINS];
    let mut paper: [Vec<f32>; BANDS] = std::array::from_fn(|_| vec![0f32; w]);
    for (band, out) in paper.iter_mut().enumerate() {
        hist.fill(0);
        let (y0, y1) = (band * h / BANDS, (band + 1) * h / BANDS);
        for row in rect.data[y0 * w..y1 * w].chunks_exact(w) {
            for (x, &v) in row.iter().enumerate() {
                hist[x * BINS + usize::from(v >> 2)] += 1;
            }
        }
        let target = ((y1 - y0) as f32 * 0.6) as u32;
        for (x, value) in out.iter_mut().enumerate() {
            let mut seen = 0u32;
            for (bin, &count) in hist[x * BINS..(x + 1) * BINS].iter().enumerate() {
                seen += u32::from(count);
                if seen > target {
                    *value = (bin * 4 + 2) as f32;
                    break;
                }
            }
        }
    }
    Columns {
        w,
        h,
        paper,
        band_text,
        text_mask,
        text_count,
    }
}

/// Box-smooths a profile with a `2 * radius + 1` window.
pub fn smooth(values: &[f32], radius: usize) -> Vec<f32> {
    let mut prefix = Vec::with_capacity(values.len() + 1);
    prefix.push(0.0f32);
    for &v in values {
        prefix.push(prefix[prefix.len() - 1] + v);
    }
    (0..values.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(radius), (i + radius + 1).min(values.len()));
            (prefix[b] - prefix[a]) / (b - a) as f32
        })
        .collect()
}

/// Neighbour text narrower than this fraction of the main text block is dropped: only a
/// substantial page is kept (a strip of a few words per line reads as garbage).
pub const MIN_NEIGHBOUR_TEXT: f32 = 0.65;

/// A full-height text-free gap at least this wide (fraction of the outline width) between the
/// main text and a real neighbouring block is a gutter.
const MIN_WIDE_GAP: f32 = 0.03;

/// Text mass beyond a gap, relative to the main block, from which it is a neighbouring page
/// rather than specks at a hand's edge (recorded strips: 0.14-0.26; specks: ~0.01).
const MIN_NEIGHBOUR_MASS: f32 = 0.03;

/// Ranking bonus of a gutter with real facing text over a shading valley on the other side.
const TEXT_EVIDENCE: f32 = 100.0;

/// Spine shading, as a fraction of the configured minimum, that confirms a gap next to a real
/// neighbouring block.
const WEAK_SHADING: f32 = 0.45;

/// Text lines on the two sides of a gap correlate less than this when they belong to two
/// different pages.
const MAX_LINE_CORRELATION: f32 = 0.3;

/// Which side of the gutter the framed page lies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MainSide {
    Left,
    Right,
}

/// A gutter found in a rectified outline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Split {
    /// Gutter position at the top edge (fraction of the outline width).
    pub top: f32,
    /// Gutter position at the bottom edge (fraction of the outline width).
    pub bottom: f32,
    /// Side of the framed (main) page.
    pub main: MainSide,
    /// Whether the far side holds enough text to be kept as a page region of its own.
    pub keep_other: bool,
    /// Evidence used to rank the two sides: shading depth (0-255) plus the neighbour's text.
    pub depth: f32,
}

/// Columns `[start, end)` of a text block and its text mass.
#[derive(Clone, Copy, Debug)]
struct Run {
    start: usize,
    end: usize,
    mass: f32,
}

impl Run {
    const fn width(&self) -> usize {
        self.end - self.start
    }
}

/// Text blocks: runs of columns holding text (narrow gaps are merged, specks dropped).
fn text_runs(text: &[f32], threshold: f32, min_width: usize) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    let mut x = 0;
    while x < text.len() {
        if text[x] < threshold {
            x += 1;
            continue;
        }
        let start = x;
        let mut mass = 0.0;
        while x < text.len() && text[x] >= threshold {
            mass += text[x];
            x += 1;
        }
        match runs.last_mut() {
            Some(last) if start - last.end < 2 => {
                last.end = x;
                last.mass += mass;
            }
            _ => runs.push(Run {
                start,
                end: x,
                mass,
            }),
        }
    }
    let main_mass = runs.iter().map(|r| r.mass).fold(0.0, f32::max);
    runs.retain(|r| r.mass >= main_mass * 0.005 && r.width() >= min_width);
    runs
}

/// Horizontal offset of the sheared profile at relative height `v` (0 top, 1 bottom).
fn offset(shear: i32, v: f32) -> i32 {
    (shear as f32 * (v - 0.5)).round() as i32
}

/// Text profile with band `b` sampled `offset(shear, v_b)` columns to the side, so a gutter
/// slanted by `shear` columns over the height becomes vertical.
fn sheared_text(columns: &Columns, shear: i32) -> Vec<f32> {
    let w = columns.w as i32;
    let mut profile = vec![0f32; columns.w];
    for (band, values) in columns.band_text.iter().enumerate() {
        let off = offset(shear, (band as f32 + 0.5) / TEXT_BANDS as f32);
        for (x, out) in profile.iter_mut().enumerate() {
            let source = x as i32 + off;
            if (0..w).contains(&source) {
                *out += values[source as usize];
            }
        }
    }
    profile
}

/// A text block layout at one shear: the main block and the gap to the nearest neighbouring
/// block on each side.
struct Layout {
    shear: i32,
    runs: Vec<Run>,
    main: usize,
}

impl Layout {
    fn main(&self) -> Run {
        self.runs[self.main]
    }

    /// Text-free gap `[lo, hi)` between the main block and its neighbour towards `side`
    /// (the opposite of the main page's side).
    fn gap(&self, main_side: MainSide) -> Option<(usize, usize)> {
        let main = self.main();
        match main_side {
            MainSide::Right => self
                .main
                .checked_sub(1)
                .map(|i| (self.runs[i].end, main.start)),
            MainSide::Left => self.runs.get(self.main + 1).map(|r| (main.end, r.start)),
        }
    }

    /// Text mass beyond the gap on the neighbour's side.
    fn other_mass(&self, main_side: MainSide) -> f32 {
        let others = match main_side {
            MainSide::Right => &self.runs[..self.main],
            MainSide::Left => &self.runs[self.main + 1..],
        };
        others.iter().map(|r| r.mass).sum()
    }

    /// Text width beyond the gap on the neighbour's side.
    fn other_text(&self, main_side: MainSide) -> f32 {
        let others = match main_side {
            MainSide::Right => &self.runs[..self.main],
            MainSide::Left => &self.runs[self.main + 1..],
        };
        others.iter().map(|r| r.width() as f32).sum()
    }
}

fn layout(columns: &Columns, shear: i32) -> Option<Layout> {
    let text = sheared_text(columns, shear);
    let mut sorted = text.clone();
    sorted.sort_by(f32::total_cmp);
    let reference = sorted[sorted.len() * 4 / 5];
    if reference <= 0.0 {
        return None;
    }
    let runs = text_runs(&text, (reference * 0.1).max(1.0), (columns.w / 100).max(2));
    let main = runs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.mass.total_cmp(&b.1.mass))?
        .0;
    (runs[main].width() * 4 >= columns.w).then_some(Layout { shear, runs, main })
}

/// A gutter candidate between `lo` and `hi` (columns), measured per band.
struct Valley {
    /// Gutter column at the top and bottom edge.
    top: f32,
    bottom: f32,
    depth: f32,
}

/// Per band, the paper column in `[lo, hi)` that is darkest relative to the paper on both
/// sides (the main page side must be at least `min_far` brighter, the far side `min_far`),
/// fitted with a straight (possibly slanted) line through the bands that agree.
fn valley(columns: &Columns, lo: usize, hi: usize, main: MainSide, min_far: f32) -> Option<Valley> {
    let w = columns.w;
    let side = (w * 4 / 100).max(3);
    let skip = (w * 3 / 200).max(2);
    let (lo, hi) = (lo.max(skip + 2), hi.min(w.saturating_sub(skip + 2)));
    if hi <= lo + 1 {
        return None;
    }
    let mut points: Vec<(f32, f32, f32)> = Vec::with_capacity(BANDS);
    for (band, profile) in columns.paper.iter().enumerate() {
        let profile = smooth(profile, 1);
        let mut prefix = Vec::with_capacity(w + 1);
        prefix.push(0.0f32);
        for &v in &profile {
            prefix.push(prefix[prefix.len() - 1] + v);
        }
        let mean = |a: usize, b: usize| {
            let (a, b) = (a.min(w), b.min(w));
            (b > a).then(|| (prefix[b] - prefix[a]) / (b - a) as f32)
        };
        let mut best: Option<(usize, f32)> = None;
        for (x, &value) in profile.iter().enumerate().take(hi).skip(lo) {
            let (Some(left), Some(right)) = (
                mean(x.saturating_sub(skip + side), x - skip),
                mean(x + skip + 1, x + skip + 1 + side),
            ) else {
                continue;
            };
            let (near, far) = match main {
                MainSide::Left => (left, right),
                MainSide::Right => (right, left),
            };
            if far - value < min_far {
                continue;
            }
            let depth = near - value;
            if best.is_none_or(|b| depth > b.1) {
                best = Some((x, depth));
            }
        }
        if let Some((x, depth)) = best {
            let v = (band as f32 + 0.5) / BANDS as f32;
            points.push((v, x as f32 + 0.5, depth));
        }
    }
    // Least-squares line x = a + b v; drop bands off the line (a finger or a ragged edge).
    let fit = |points: &[(f32, f32, f32)]| {
        let n = points.len() as f32;
        let mv = points.iter().map(|p| p.0).sum::<f32>() / n;
        let mx = points.iter().map(|p| p.1).sum::<f32>() / n;
        let (mut svv, mut svx) = (0.0f32, 0.0f32);
        for p in points {
            svv += (p.0 - mv) * (p.0 - mv);
            svx += (p.0 - mv) * (p.1 - mx);
        }
        let b = if svv > 0.0 { svx / svv } else { 0.0 };
        (mx - b * mv, b)
    };
    let tolerance = (w as f32 * 0.02).max(3.0);
    let residual = |p: &(f32, f32, f32), (a, b): (f32, f32)| (p.1 - (a + b * p.0)).abs();
    loop {
        if points.len() < 2 {
            return None;
        }
        let line = fit(&points);
        let (worst, r) = points
            .iter()
            .enumerate()
            .map(|(i, p)| (i, residual(p, line)))
            .max_by(|x, y| x.1.total_cmp(&y.1))?;
        if r <= tolerance {
            let mut depths: Vec<f32> = points.iter().map(|p| p.2).collect();
            depths.sort_by(f32::total_cmp);
            return Some(Valley {
                top: line.0,
                bottom: line.0 + line.1,
                depth: depths[(depths.len() - 1) / 2],
            });
        }
        // Prefer dropping the shallowest band when two disagree.
        let drop = if points.len() == 2 {
            usize::from(points[1].2 < points[0].2)
        } else {
            worst
        };
        points.remove(drop);
    }
}

/// Pearson correlation of the text rows just left of `lo` and just right of `hi` (sheared):
/// text lines that continue across a gap (one page) correlate, lines of two different pages
/// drift apart.
fn line_correlation(columns: &Columns, lo: usize, hi: usize, shear: i32) -> f32 {
    let (w, h) = (columns.w, columns.h);
    let strip = (w * 8 / 100).max(3) as i32;
    let sum = |row: &[u8], x0: i32, x1: i32| -> f32 {
        let (x0, x1) = (
            x0.clamp(0, w as i32) as usize,
            x1.clamp(0, w as i32) as usize,
        );
        row[x0..x1.max(x0)].iter().map(|&m| f32::from(m)).sum()
    };
    let (mut left, mut right) = (Vec::with_capacity(h), Vec::with_capacity(h));
    for (y, row) in columns.text_mask.chunks_exact(w).enumerate() {
        let off = offset(shear, (y as f32 + 0.5) / h as f32);
        let (lo, hi) = (lo as i32 + off, hi as i32 + off);
        left.push(sum(row, lo - strip, lo));
        right.push(sum(row, hi, hi + strip));
    }
    let n = h as f32;
    let (ml, mr) = (left.iter().sum::<f32>() / n, right.iter().sum::<f32>() / n);
    let (mut slr, mut sll, mut srr) = (0.0f32, 0.0f32, 0.0f32);
    for (l, r) in left.iter().zip(&right) {
        slr += (l - ml) * (r - mr);
        sll += (l - ml) * (l - ml);
        srr += (r - mr) * (r - mr);
    }
    if sll <= 0.0 || srr <= 0.0 {
        return 0.0;
    }
    slr / (sll * srr).sqrt()
}

/// Median over bands of the deepest paper valley (darker than both sides) within `reach`
/// columns of the sheared gap `[lo, hi)`.
fn shading_near(columns: &Columns, lo: usize, hi: usize, shear: i32) -> f32 {
    let w = columns.w as i32;
    let side = (w * 4 / 100).max(3);
    let skip = (w * 3 / 200).max(2);
    let reach = (w * 5 / 100).max(3);
    let mut depths: Vec<f32> = columns
        .paper
        .iter()
        .enumerate()
        .map(|(band, profile)| {
            let profile = smooth(profile, 1);
            let off = offset(shear, (band as f32 + 0.5) / BANDS as f32);
            let mean = |a: i32, b: i32| {
                profile[a as usize..b as usize].iter().sum::<f32>() / (b - a) as f32
            };
            let from = (lo as i32 + off - reach).max(skip + side);
            let to = (hi as i32 + off + reach).min(w - skip - side - 1);
            (from..to)
                .map(|x| {
                    let left = mean(x - skip - side, x - skip);
                    let right = mean(x + skip + 1, x + skip + 1 + side);
                    left.min(right) - profile[x as usize]
                })
                .fold(0.0f32, f32::max)
        })
        .collect();
    depths.sort_by(f32::total_cmp);
    depths[BANDS / 2]
}

/// Looks for a book gutter anywhere in a rectified outline.
///
/// * Neighbour page with text: a text-free gap (possibly slanted) between the main text block
///   and another text block, confirmed by gutter shading near the gap or by text lines that
///   do not continue across it.
/// * Blank neighbour page: a paper shading valley between the main text block and the outline
///   edge, with brighter paper on both sides.
///
/// Of the two sides, the one with the deeper shading wins.
pub fn find_split(rect: &GrayImage, min_shading: f32) -> Option<Split> {
    let columns = columns(rect);
    let w = columns.w;
    if w < 40 || columns.text_count < 20 {
        return None;
    }
    let max_shear = (w * 8 / 100) as i32;
    let layouts: Vec<Layout> = (-max_shear / 2..=max_shear / 2)
        .filter_map(|k| layout(&columns, 2 * k))
        .collect();
    let straight = layouts.iter().find(|l| l.shear == 0)?;
    let edge = (w * 2 / 100).max(2);
    let mut best: Option<Split> = None;
    for main_side in [MainSide::Right, MainSide::Left] {
        // The shear that opens the widest gap to a neighbouring text block.
        let widest = layouts
            .iter()
            .filter_map(|l| l.gap(main_side).map(|(lo, hi)| (l, lo, hi)))
            .max_by_key(|&(l, lo, hi)| (hi - lo, -l.shear.abs()));
        let (top, bottom, depth, other_text, main_width) = if let Some((l, lo, hi)) = widest {
            let shading = shading_near(&columns, lo, hi, l.shear);
            let correlation = line_correlation(&columns, lo, hi, l.shear);
            // Inside one single-column page no text-free gap runs the full height, so a gap
            // next to a real block of text (not a few specks at a hand's edge) is a gutter
            // when it is wide, the lines do not continue across it, or the spine is shaded
            // at all; a clearly shaded spine needs nothing else.
            let other_mass = l.other_mass(main_side) / l.main().mass.max(1.0);
            let wide = (hi - lo) as f32 >= MIN_WIDE_GAP * w as f32;
            let weak = wide
                || correlation <= MAX_LINE_CORRELATION
                || shading >= WEAK_SHADING * min_shading;
            if shading < min_shading && !(weak && other_mass >= MIN_NEIGHBOUR_MASS) {
                continue;
            }
            let center = (lo + hi) as f32 / 2.0;
            let half = l.shear as f32 / 2.0;
            (
                center - half,
                center + half,
                // Ranking: shading and how much of a page lies beyond the gap; facing text is
                // stronger evidence than any shading valley in a margin (hand shadow, curl).
                shading
                    + 20.0 * other_mass.min(1.0)
                    + if other_mass >= MIN_NEIGHBOUR_MASS {
                        TEXT_EVIDENCE
                    } else {
                        0.0
                    },
                l.other_text(main_side),
                l.main().width() as f32,
            )
        } else {
            let main = straight.main();
            let (lo, hi) = match main_side {
                MainSide::Right => (edge, main.start),
                MainSide::Left => (main.end, w - edge),
            };
            let Some(valley) = valley(&columns, lo, hi, main_side, min_shading * 0.3) else {
                continue;
            };
            if valley.depth < min_shading {
                continue;
            }
            (
                valley.top,
                valley.bottom,
                valley.depth,
                0.0,
                main.width() as f32,
            )
        };
        let split = Split {
            top: top / w as f32,
            bottom: bottom / w as f32,
            main: main_side,
            keep_other: other_text >= MIN_NEIGHBOUR_TEXT * main_width,
            depth,
        };
        if best.is_none_or(|b| split.depth > b.depth) {
            best = Some(split);
        }
    }
    best
}
