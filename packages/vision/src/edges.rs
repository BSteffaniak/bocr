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

/// Gap kept between the moved side and the text it no longer cuts, as a fraction of the
/// region width (a few pixels of neighbour gap rather than clipped letters).
const MARGIN: f32 = 0.006;

/// A vertical side of a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// A gap inside the side at least this wide (fraction of the region width) is the gutter, so
/// text crossing the side belongs to the neighbouring page.
const MIN_INWARD_GAP: f32 = 0.015;

/// Text must sit on surroundings at least this percentage as bright as the paper.
const PAPER_PERCENT: u64 = 40;

/// Text the side may cut on its inner side and still be the neighbour's last letters (fraction
/// of the region width): about one short word.
const MAX_FEW_LETTERS: f32 = 0.03;

/// A gap behind those letters at least this wide is the gutter.
const MIN_NEAR_GAP: f32 = 0.006;

/// Text components straddling the side in one band before that band alone moves it.
const MIN_SINGLE_BAND_CUTS: usize = 3;

/// Rows within this fraction of the region's top or bottom are ignored (page edges, curled
/// corners and the background there are no text lines).
const END_ROWS: f32 = 0.05;

/// Text found across one side.
struct Band {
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
    let mut profile: [Vec<u32>; BANDS] = std::array::from_fn(|_| vec![0; cols]);
    for (y, row) in labels.labels.chunks_exact(cols).enumerate() {
        let counts = &mut profile[(y * BANDS / rows).min(BANDS - 1)];
        for (count, &label) in counts.iter_mut().zip(row) {
            *count += u32::from(label != 0 && is_text[label as usize - 1]);
        }
    }
    let edge = (cols / 2) as u32;
    let mut straddling: [Vec<(u32, u32)>; BANDS] = std::array::from_fn(|_| Vec::new());
    for (c, _) in labels.components.iter().zip(&is_text).filter(|(_, t)| **t) {
        if c.min_x < edge && c.max_x > edge {
            let center = (c.min_y + c.max_y) as usize / 2;
            straddling[(center * BANDS / rows).min(BANDS - 1)].push((c.min_y, c.max_y + 1));
        }
    }
    Some(Band {
        cols,
        profile,
        straddling,
    })
}

/// Number of text lines with letters cut by `side` of a region (pixels of `image`): text
/// components straddling the side, merged per line.
pub fn cut_lines(image: &GrayImage, corners: &Corners, side: Side) -> usize {
    let Some(band) = band(image, corners, side) else {
        return 0;
    };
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

/// Where (inward distance, fraction of the region width; negative = outwards) the side should
/// run in one band of rows so that no text crosses it, or `None` when none crosses it here.
///
/// * A gap just inside (behind a few letters): the side cut the neighbour's line ends; it
///   moves into that gap.
/// * Otherwise outwards over the cut text: into the middle of the gap beyond it (neighbour text
///   follows) or just past it (blank paper or background follows).
/// * Otherwise into a gutter-wide gap further inside (the side ran through neighbour text).
fn target(band: &Band, index: usize) -> Option<f32> {
    if band.straddling[index].len() < 2 {
        return None;
    }
    let profile = &band.profile[index];
    let cols = band.cols;
    let edge = cols / 2;
    let occupied = |c: usize| profile[c] >= 2;
    let step = 2.0 * REACH / cols as f32;
    let at = |col: f32| (col + 0.5) * step - REACH;
    // Inwards: the text the side runs through, then the gap behind it.
    let mut c = edge;
    while c + 1 < cols && occupied(c) {
        c += 1;
    }
    let inner_text = (c - edge) as f32 * step;
    let inner_gap_start = c;
    while c + 1 < cols && !occupied(c) {
        c += 1;
    }
    let inner_gap = (c - inner_gap_start) as f32 * step;
    let inner_bounded = c + 1 < cols;
    let inner_middle = at((inner_gap_start + c) as f32 / 2.0);
    if inner_bounded && inner_text <= MAX_FEW_LETTERS && inner_gap >= MIN_NEAR_GAP.max(2.0 * step) {
        return Some(inner_middle);
    }
    // Outwards: over the cut text, then over the gap that follows.
    let mut c = edge;
    while c > 0 && occupied(c) {
        c -= 1;
    }
    let gap_start = c;
    while c > 0 && !occupied(c) {
        c -= 1;
    }
    if gap_start > 0 && gap_start - c >= 2 {
        return Some(if c == 0 {
            // Blank outside (paper or background): stop just past the text.
            at(gap_start as f32) - MARGIN
        } else {
            // Neighbour text beyond the gap: cut through its middle.
            at((gap_start + c) as f32 / 2.0)
        });
    }
    // The side runs inside the neighbour's text: move inwards to the gutter.
    (inner_bounded && inner_gap >= MIN_INWARD_GAP).then_some(inner_middle)
}

/// Moves the left and right sides of a region where they cut through text (into the middle
/// of the gap next to the text, or just past it), keeping them inside the frame. Returns the
/// (possibly) corrected corners.
pub fn uncut(image: &GrayImage, corners: &Corners) -> Corners {
    let mut out = *corners;
    let (w, h) = (image.width as f32, image.height as f32);
    for side in [Side::Left, Side::Right] {
        let Some(band) = band(image, corners, side) else {
            continue;
        };
        // Outward shift per band (positive = outwards).
        let shifts: Vec<(f32, f32)> = (0..BANDS)
            .filter_map(|b| target(&band, b).map(|t| ((b as f32 + 0.5) / BANDS as f32, -t)))
            .collect();
        // One band can be fooled (a curled corner, a hand's edge): alone it must show several
        // cut lines and need an outward move.
        let single_ok = shifts.len() == 1 && shifts[0].1 > 0.0 && {
            let b = ((shifts[0].0 * BANDS as f32) as usize).min(BANDS - 1);
            band.straddling[b].len() >= MIN_SINGLE_BAND_CUTS
        };
        if shifts.is_empty() || (shifts.len() == 1 && !single_ok) {
            continue;
        }
        let outward = shifts.iter().all(|t| t.1 > 0.0);
        let (a, slope) = if outward && shifts.iter().all(|t| t.0 > 0.5) {
            // Only the lower part is cut (e.g. an arm skewed the outline): pivot on the top.
            let slope = shifts.iter().map(|&(v, t)| t / v).fold(0.0f32, f32::max);
            (0.0, slope)
        } else if outward && shifts.iter().all(|t| t.0 < 0.5) {
            // Only the upper part is cut: pivot on the bottom.
            let slope = shifts
                .iter()
                .map(|&(v, t)| t / (1.0 - v))
                .fold(0.0f32, f32::max);
            (slope, -slope)
        } else {
            let n = shifts.len() as f32;
            let mv = shifts.iter().map(|t| t.0).sum::<f32>() / n;
            let ms = shifts.iter().map(|t| t.1).sum::<f32>() / n;
            let (mut svv, mut svs) = (0.0f32, 0.0f32);
            for &(v, t) in &shifts {
                svv += (v - mv) * (v - mv);
                svs += (v - mv) * (t - ms);
            }
            let slope = if svv > 0.0 { svs / svv } else { 0.0 };
            let mut a = ms - slope * mv;
            // When every band needs to move outwards, every band's need is met (erring towards
            // a few pixels of gap rather than clipped letters).
            if outward {
                a += shifts
                    .iter()
                    .map(|&(v, t)| t - (a + slope * v))
                    .fold(0.0f32, f32::max);
            }
            (a, slope)
        };
        let (top, bottom) = (a.clamp(-REACH, REACH), (a + slope).clamp(-REACH, REACH));
        let Some(map) = Homography::square_to_quad(corners) else {
            continue;
        };
        let clamp = |(x, y): (f32, f32)| (x.clamp(0.0, w), y.clamp(0.0, h));
        match side {
            Side::Left => {
                out[0] = clamp(map.map(-top, 0.0));
                out[3] = clamp(map.map(-bottom, 1.0));
            }
            Side::Right => {
                out[1] = clamp(map.map(1.0 + top, 0.0));
                out[2] = clamp(map.map(1.0 + bottom, 1.0));
            }
        }
        log::trace!("vision.edges.uncut side={side:?} top={top:.3} bottom={bottom:.3}");
    }
    out
}
