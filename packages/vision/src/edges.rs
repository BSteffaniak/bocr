//! Page sides that cut through text: detection and correction.
//!
//! A region side between the framed page and its neighbour (the gutter) must run through the
//! text-free gap, never through the first or last letters of the lines. The side is examined
//! in a band across it (rectified from the region's homography, extended outwards): where
//! printed text crosses the side, the side is moved outwards to the middle of the next
//! text-free gap, or just past the text when the outside is blank.

// Pixel math: coordinates are bounded by image dimensions (far below 2^24), so the int/float
// conversions here cannot lose meaningful precision. `mul_add` compiles to a slow libm call on
// targets built without FMA, so plain arithmetic is used deliberately.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

use bocr_vision_models::GrayImage;

use crate::detect::Corners;
use crate::imaging::{
    Component, Homography, Integral, histogram, label_components, percentile, quad_size, warp_quad,
};
use crate::metrics::{ink_half_window, ink_mask};

/// Band examined on each side of a region side, as a fraction of the region width.
const REACH: f32 = 0.3;

/// Horizontal bands in which the side is examined (the gutter may be slanted).
const BANDS: usize = 4;

/// Paper kept between a side and the text block (fraction of the region width, ~1.5
/// x-heights): OCR counts lines that touch the image border as cut.
pub const MARGIN: f32 = 0.02;

/// A text-free gap at least this wide (fraction of the region width) is the gutter.
const MIN_GUTTER_GAP: f32 = 0.012;

/// Widest block of neighbour text that can sit inside a region before its gutter gap (line
/// ends or starts of the facing page leaking in past the gutter).
const MAX_LEAK: f32 = 0.12;

/// Narrowest run of text columns where text starts (fraction of the region width); crease
/// and shadow lines along the gutter are narrower.
const MIN_TEXT_RUN: f32 = 0.01;

/// Narrowest run of text columns that counts as facing text (fraction of the region width).
const MIN_BLOCK: f32 = 0.02;

/// Text components straddling the side in one band before that band alone moves it.
const MIN_SINGLE_BAND_CUTS: usize = 3;

/// A vertical side of a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// Text must sit on surroundings at least this percentage as bright as the paper.
const PAPER_PERCENT: u64 = 40;

/// Rows within this fraction of the region's top or bottom are ignored (page edges, curled
/// corners and the background there are no text lines).
const END_ROWS: f32 = 0.05;

/// Text found across one side.
struct Band {
    /// Rows per horizontal band.
    rows_each: usize,
    /// Columns of the band (column `cols / 2` is the side; lower columns lie outside).
    cols: usize,
    /// Text pixels per column, per horizontal band of rows.
    profile: [Vec<u32>; BANDS],
    /// Text components straddling the side: `(top row, bottom row)` (exclusive), per band.
    straddling: [Vec<(u32, u32)>; BANDS],
}

/// Rectifies the band across `side` of `corners` and finds the text in it.
fn band(image: &GrayImage, corners: &Corners, side: Side) -> Option<Band> {
    let map = Homography::square_to_quad(corners)?;
    let (qw, qh) = quad_size(corners);
    let rows = qh.round() as usize;
    let cols = ((2.0 * REACH * qw).round() as usize) & !1;
    if rows < 32 || cols < 8 {
        return None;
    }
    // Inward distance d (fraction of the width) per column: -REACH outside .. +REACH inside.
    let to_u = |d: f32| match side {
        Side::Left => d,
        Side::Right => 1.0 - d,
    };
    let (outer, inner) = (to_u(-REACH), to_u(REACH));
    // Corners of the band in frame pixels: outer edge first so that column 0 lies outside.
    let band_corners = [
        map.map(outer, 0.0),
        map.map(inner, 0.0),
        map.map(inner, 1.0),
        map.map(outer, 1.0),
    ];
    let strip = warp_quad(image, &band_corners, cols, rows);
    let half_window = ink_half_window(qw as usize, rows);
    let ink = ink_mask(&strip, half_window);
    let labels = label_components(&ink, cols, rows, true);
    let max_height = ((rows as f32 * 0.03) as u32).max(3);
    let (first, last) = (
        (rows as f32 * END_ROWS) as u32,
        (rows as f32 * (1.0 - END_ROWS)) as u32,
    );
    // Print sits on paper: the surroundings of a text component are bright. Texture of the
    // desk or a sleeve beyond the page is not text.
    let paper = percentile(&histogram(&strip.data), 0.9);
    let integral = Integral::new(&strip.data, cols, rows);
    let on_paper = |c: &Component| {
        let r = 2 * half_window;
        let (cx, cy) = (
            u32::midpoint(c.min_x, c.max_x) as usize,
            u32::midpoint(c.min_y, c.max_y) as usize,
        );
        let (x0, x1) = (cx.saturating_sub(r), (cx + r + 1).min(cols));
        let (y0, y1) = (cy.saturating_sub(r), (cy + r + 1).min(rows));
        let area = ((x1 - x0) * (y1 - y0)) as u64;
        u64::from(integral.sum(x0, y0, x1, y1)) * 100 >= u64::from(paper) * area * PAPER_PERCENT
    };
    let is_text: Vec<bool> = labels
        .components
        .iter()
        .map(|c| {
            c.area >= 3
                && (2..=max_height).contains(&c.height())
                && c.width() < cols as u32
                && c.min_y >= first
                && c.max_y < last
                && on_paper(c)
        })
        .collect();
    // Columns that leave the image in a band hold replicated edge pixels (streaks), not text.
    let strip_map = Homography::square_to_quad(&band_corners)?;
    let (iw, ih) = (image.width as f32, image.height as f32);
    let valid: Vec<[bool; BANDS]> = (0..cols)
        .map(|c| {
            let u = (c as f32 + 0.5) / cols as f32;
            std::array::from_fn(|b| {
                [b as f32 / BANDS as f32, (b + 1) as f32 / BANDS as f32]
                    .iter()
                    .all(|&v| {
                        let (x, y) = strip_map.map(u, v);
                        (0.0..iw).contains(&x) && (0.0..ih).contains(&y)
                    })
            })
        })
        .collect();
    let band_of = |y: usize| (y * BANDS / rows).min(BANDS - 1);
    let mut profile: [Vec<u32>; BANDS] = std::array::from_fn(|_| vec![0; cols]);
    for (y, row) in labels.labels.chunks_exact(cols).enumerate() {
        let b = band_of(y);
        let counts = &mut profile[b];
        for (c, (count, &label)) in counts.iter_mut().zip(row).enumerate() {
            *count += u32::from(label != 0 && is_text[label as usize - 1] && valid[c][b]);
        }
    }
    let edge = (cols / 2) as u32;
    let mut straddling: [Vec<(u32, u32)>; BANDS] = std::array::from_fn(|_| Vec::new());
    for (c, _) in labels.components.iter().zip(&is_text).filter(|(_, t)| **t) {
        let b = band_of(u32::midpoint(c.min_y, c.max_y) as usize);
        if c.min_x < edge && c.max_x > edge && valid[c.min_x as usize][b] {
            straddling[b].push((c.min_y, c.max_y + 1));
        }
    }
    Some(Band {
        rows_each: rows / BANDS,
        cols,
        profile,
        straddling,
    })
}

/// Text lines with letters cut by the side: text components straddling it, merged per line.
fn count_lines(band: &Band) -> usize {
    let mut spans: Vec<(u32, u32)> = band.straddling.iter().flatten().copied().collect();
    spans.sort_unstable();
    let mut lines = 0;
    let mut end = 0;
    for (top, bottom) in spans {
        if top >= end {
            lines += 1;
        }
        end = end.max(bottom);
    }
    lines
}

/// Where one band of rows wants the side.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Want {
    /// At most this far inside (inward distance, fraction of the region width): text is cut
    /// or closer than the margin.
    AtMost(f32),
    /// At least this far inside: the facing page's text leaks in before the gutter gap.
    AtLeast(f32),
}

/// What one band of rows needs from the side, or `None` when the side is fine there.
///
/// * Neighbour text right at the side, then a gutter gap, then the main text: the side moved
///   past the gutter; it goes back into the middle of the gap.
/// * Letters cut, or text closer than [`MARGIN`]: the side moves outwards to keep the margin
///   of paper, but at most to the middle of the gap when facing text follows beyond it.
fn want(band: &Band, index: usize) -> Option<Want> {
    let profile = &band.profile[index];
    let cols = band.cols;
    let edge = cols / 2;
    let occupied = |c: usize| profile[c] >= 2;
    let step = 2.0 * REACH / cols as f32;
    let at = |col: f32| (col + 0.5) * step - REACH;
    // Text starts where a run of text columns starts (a crease or shadow line is narrower).
    let run = ((MIN_TEXT_RUN / step).ceil() as usize).max(2);
    let inner = (edge..cols.saturating_sub(run)).find(|&c| (c..c + run).all(&occupied))?;
    // Leak: a narrow block starting at the side, then a gutter-wide gap, then the main text.
    if (inner - edge) as f32 * step <= 0.01 {
        let block_end = (inner..cols).find(|&c| !occupied(c)).unwrap_or(cols);
        let gap_end = (block_end..cols).find(|&c| occupied(c)).unwrap_or(cols);
        let block = (block_end - inner) as f32 * step;
        let gap = (gap_end - block_end) as f32 * step;
        // Scraps of real print (line starts or ends of the facing page), not specks at a hand.
        let ink: u32 = profile[inner..block_end].iter().sum();
        let printed =
            block_end - inner >= run && ink as usize * 40 >= (block_end - inner) * band.rows_each;
        if gap_end < cols && gap >= MIN_GUTTER_GAP && block <= MAX_LEAK && printed {
            return Some(Want::AtLeast(at((block_end + gap_end) as f32 / 2.0)));
        }
    }
    // The text the side should keep its margin from: the cut letters' outer end, or the text
    // start inside.
    let cut = band.straddling[index].len() >= 2 && occupied(edge);
    let text_start = if cut {
        (0..=edge)
            .rev()
            .find(|&c| !occupied(c))
            .map_or(0, |c| c + 1)
    } else {
        inner
    };
    let clearance = (text_start as f32 - edge as f32) * step;
    if !cut && clearance >= MARGIN {
        return None;
    }
    // Facing text outside (a real block, not specks of a shadow or crease line): the side
    // may go at most to the middle of the gap before it.
    let min_block = ((MIN_BLOCK / step).ceil() as usize).max(2);
    let outer = (min_block..text_start)
        .rev()
        .find(|&c| (c + 1 - min_block..=c).all(&occupied));
    let wanted = at(text_start as f32) - MARGIN;
    Some(Want::AtMost(outer.map_or_else(
        || wanted.max(-REACH),
        |o| wanted.max(at((o + text_start) as f32 / 2.0)),
    )))
}

/// Moves the left and right sides of a region so that they never cut letters, keep a
/// [`MARGIN`] of paper beyond the text, and stop at the gutter before the facing page's text.
/// Sides stay inside the frame. Returns the (possibly) corrected corners.
pub fn uncut(image: &GrayImage, corners: &Corners) -> Corners {
    let mut out = *corners;
    let (w, h) = (image.width as f32, image.height as f32);
    for side in [Side::Left, Side::Right] {
        let Some(band) = band(image, corners, side) else {
            continue;
        };
        let wants: Vec<(f32, Want)> = (0..BANDS)
            .filter_map(|b| want(&band, b).map(|w| ((b as f32 + 0.5) / BANDS as f32, w)))
            .collect();
        let Some((top, bottom)) = place(&band, &wants) else {
            continue;
        };
        let Some(map) = Homography::square_to_quad(corners) else {
            continue;
        };
        let (top, bottom) = (top.clamp(-REACH, REACH), bottom.clamp(-REACH, REACH));
        let clamp = |(x, y): (f32, f32)| (x.clamp(0.0, w), y.clamp(0.0, h));
        match side {
            Side::Left => {
                out[0] = clamp(map.map(top, 0.0));
                out[3] = clamp(map.map(bottom, 1.0));
            }
            Side::Right => {
                out[1] = clamp(map.map(1.0 - top, 0.0));
                out[2] = clamp(map.map(1.0 - bottom, 1.0));
            }
        }
        log::trace!("vision.edges.place side={side:?} top={top:.3} bottom={bottom:.3}");
    }
    out
}

/// A straight side (inward distance at the top and bottom) meeting the bands' wants, or `None`
/// to leave it.
fn place(band: &Band, wants: &[(f32, Want)]) -> Option<(f32, f32)> {
    if wants.is_empty() {
        return None;
    }
    let at_most: Vec<(f32, f32)> = wants
        .iter()
        .filter_map(|&(v, w)| match w {
            Want::AtMost(t) => Some((v, t)),
            Want::AtLeast(_) => None,
        })
        .collect();
    let at_least: Vec<(f32, f32)> = wants
        .iter()
        .filter_map(|&(v, w)| match w {
            Want::AtLeast(t) => Some((v, t)),
            Want::AtMost(_) => None,
        })
        .collect();
    // One band alone can be fooled (a curled corner, a hand's edge) when it asks for a big
    // move: it must show several cut lines.
    if wants.len() == 1 {
        let (v, w) = wants[0];
        let b = ((v * BANDS as f32) as usize).min(BANDS - 1);
        let big = match w {
            Want::AtMost(t) => t < -2.0 * MARGIN,
            Want::AtLeast(_) => false,
        };
        if big && band.straddling[b].len() < MIN_SINGLE_BAND_CUTS {
            return None;
        }
    }
    if at_most.is_empty() {
        // Only leaks: the side moves inwards to the deepest gap (a line through the wants).
        let (a, slope) = fit(&at_least);
        let raise = at_least
            .iter()
            .map(|&(v, t)| t - (a + slope * v))
            .fold(0.0f32, f32::max);
        return Some(ends(a + raise, slope, &at_least));
    }
    // Only one half needs room (e.g. an arm skewed the outline): pivot on the other end.
    let need = |&(v, t): &(f32, f32)| (v, t.min(0.0));
    let outward: Vec<(f32, f32)> = at_most.iter().map(need).collect();
    if at_least.is_empty() && outward.iter().all(|t| t.0 > 0.5) {
        let slope = outward.iter().map(|&(v, t)| t / v).fold(0.0f32, f32::min);
        return Some((0.0, slope));
    }
    if at_least.is_empty() && outward.iter().all(|t| t.0 < 0.5) {
        let slope = outward
            .iter()
            .map(|&(v, t)| t / (1.0 - v))
            .fold(0.0f32, f32::min);
        return Some((slope, 0.0));
    }
    // A line through all wants, lowered until no band cuts or crowds its text (that matters
    // more than a scrap of the facing page).
    let all: Vec<(f32, f32)> = wants
        .iter()
        .map(|&(v, w)| match w {
            Want::AtMost(t) | Want::AtLeast(t) => (v, t),
        })
        .collect();
    let (a, slope) = fit(&all);
    let lower = at_most
        .iter()
        .map(|&(v, t)| (a + slope * v) - t)
        .fold(0.0f32, f32::max);
    Some(ends(a - lower, slope, &all))
}

/// The side's ends for the line `t = a + slope * v`, held flat beyond the bands that asked
/// for it (extrapolating a steep fit would throw a corner far off).
fn ends(a: f32, slope: f32, points: &[(f32, f32)]) -> (f32, f32) {
    let first = points.iter().map(|p| p.0).fold(1.0f32, f32::min);
    let last = points.iter().map(|p| p.0).fold(0.0f32, f32::max);
    (a + slope * first, a + slope * last)
}

/// Least-squares line `t = a + slope * v` (horizontal through a single point).
fn fit(points: &[(f32, f32)]) -> (f32, f32) {
    let n = points.len() as f32;
    let mv = points.iter().map(|p| p.0).sum::<f32>() / n;
    let mt = points.iter().map(|p| p.1).sum::<f32>() / n;
    let (mut svv, mut svt) = (0.0f32, 0.0f32);
    for &(v, t) in points {
        svv += (v - mv) * (v - mv);
        svt += (v - mv) * (t - mt);
    }
    let slope = if svv > 0.0 { svt / svv } else { 0.0 };
    (mt - slope * mv, slope)
}

/// How one side of a region meets its text.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SideCheck {
    /// Text lines whose letters the side cuts.
    pub cut_lines: usize,
    /// Smallest paper margin between the side and the text inside (fraction of the region
    /// width; `None` without text near the side).
    pub clearance: Option<f32>,
    /// Whether text of the facing page sits inside the region before a gutter gap.
    pub neighbour_ink: bool,
}

/// Checks `side` of a region (pixels of `image`).
pub fn check_side(image: &GrayImage, corners: &Corners, side: Side) -> SideCheck {
    let Some(band) = band(image, corners, side) else {
        return SideCheck::default();
    };
    let cols = band.cols;
    let edge = cols / 2;
    let step = 2.0 * REACH / cols as f32;
    let mut check = SideCheck {
        cut_lines: count_lines(&band),
        ..SideCheck::default()
    };
    for (index, profile) in band.profile.iter().enumerate() {
        let occupied = |c: usize| profile[c] >= 2;
        let run = ((0.01 / step).ceil() as usize).max(2);
        if let Some(inner) = (edge..cols.saturating_sub(run)).find(|&c| (c..c + run).all(&occupied))
        {
            let clearance = (inner - edge) as f32 * step;
            check.clearance = Some(check.clearance.map_or(clearance, |c: f32| c.min(clearance)));
        }
        check.neighbour_ink |= matches!(want(&band, index), Some(Want::AtLeast(_)));
    }
    check
}
