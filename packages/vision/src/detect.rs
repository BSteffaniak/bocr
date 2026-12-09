//! Page outline detection and two-page spread splitting on a downscaled frame.

// Pixel math: coordinates are bounded by image dimensions (far below 2^24), so the int/float
// conversions here cannot lose meaningful precision. `mul_add` compiles to a slow libm call on
// targets built without FMA, so plain arithmetic is used deliberately.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

use bocr_vision_models::{GrayImage, PageSide, Point, Quad};

use crate::analyzer::AnalyzerConfig;
use crate::edges::{Side, SideCheck, check_side, uncut};
use crate::gutter::{MainSide, Split, find_split};
use crate::imaging::{
    Component, Homography, Labels, dilate, downscale, erode, histogram, label_components, otsu,
    quad_size, warp_quad,
};
use crate::metrics::{ink_half_window, ink_mask};

/// Pixel-space corners (TL, TR, BR, BL).
pub type Corners = [(f32, f32); 4];

/// Pages found in an image.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageDetection {
    /// Whether the image shows an open two-page spread.
    pub is_spread: bool,
    /// One `Single` region, or `Left` and `Right` regions for a spread (normalized quads).
    pub regions: Vec<(PageSide, Quad)>,
}

/// Detects pages with the default [`AnalyzerConfig`]; see [`detect_pages_with`].
#[must_use]
pub fn detect_pages(image: &GrayImage) -> PageDetection {
    detect_pages_with(image, &AnalyzerConfig::default())
}

/// Detects the page outline (or text block when the page fills the frame) and splits open
/// spreads at the gutter. Works on a copy downscaled to `config.analysis_width`.
#[must_use]
pub fn detect_pages_with(image: &GrayImage, config: &AnalyzerConfig) -> PageDetection {
    let small = downscale(image, config.analysis_width);
    let detection = detect_small(&small, config);
    PageDetection {
        is_spread: detection.is_spread,
        regions: detection
            .regions
            .iter()
            .map(|(side, corners)| (*side, normalize(corners, &small)))
            .collect(),
    }
}

/// Detection result in pixel coordinates of the analyzed image.
pub struct PixelDetection {
    pub is_spread: bool,
    pub regions: Vec<(PageSide, Corners)>,
}

/// Converts pixel corners to a normalized quad.
pub fn normalize(corners: &Corners, image: &GrayImage) -> Quad {
    let (w, h) = (image.width.max(1) as f32, image.height.max(1) as f32);
    Quad {
        corners: corners.map(|(x, y)| Point {
            x: (x / w).clamp(0.0, 1.0),
            y: (y / h).clamp(0.0, 1.0),
        }),
    }
}

/// Converts a normalized quad to pixel corners of an image.
pub fn to_pixels(quad: &Quad, image: &GrayImage) -> Corners {
    let (w, h) = (image.width as f32, image.height as f32);
    quad.corners.map(|p| (p.x * w, p.y * h))
}

/// Detects the pages of an analysis-size image; no side of a region cuts through text.
pub fn detect_small(small: &GrayImage, config: &AnalyzerConfig) -> PixelDetection {
    let mut detection = split_outline(small, config);
    for (_, corners) in &mut detection.regions {
        *corners = uncut(small, corners);
    }
    detection
}

/// The page outline, split at a gutter when one is found.
fn split_outline(small: &GrayImage, config: &AnalyzerConfig) -> PixelDetection {
    let (outer, merged) = outline_at_half_resolution(small, config)
        .unwrap_or_else(|| (text_block_outline(small), false));
    let single = || PixelDetection {
        is_spread: false,
        regions: vec![(PageSide::Single, outer)],
    };
    let (qw, qh) = quad_size(&outer);
    let (rw, rh) = (qw.round() as usize, qh.round() as usize);
    if rw < 40 || rh < 20 {
        return single();
    }
    let aspect = qw / qh.max(1.0);
    let in_range = (config.spread_min_aspect..=config.spread_max_aspect).contains(&aspect);
    // The gutter only needs ~0.5% precision: search it on a copy at most SPLIT_WIDTH wide.
    let scale = (SPLIT_WIDTH / qw).min(1.0);
    let (sw, sh) = (
        ((qw * scale).round() as usize).max(rw.min(40)),
        ((qh * scale).round() as usize).max(rh.min(20)),
    );
    let rect = warp_quad(small, &outer, sw, sh);
    let split = find_split(&rect, config.gutter_min_shading).or_else(|| {
        (merged || in_range)
            .then(|| find_gutter(&rect, config))
            .flatten()
            .map(|(top, bottom)| Split {
                top,
                bottom,
                main: MainSide::Left,
                keep_other: true,
                depth: 0.0,
            })
    });
    let Some(split) = split else {
        return single();
    };
    let Some(map) = Homography::square_to_quad(&outer) else {
        return single();
    };
    let (gt, gb) = (map.map(split.top, 0.0), map.map(split.bottom, 1.0));
    let [tl, tr, br, bl] = outer;
    let left = [tl, gt, gb, bl];
    let right = [gt, tr, br, gb];
    log::trace!(
        "vision.detect.gutter aspect={aspect:.2} merged={merged} top={:.3} bottom={:.3} \
         main={:?} keep_other={} depth={:.1}",
        split.top,
        split.bottom,
        split.main,
        split.keep_other,
        split.depth
    );
    if split.keep_other {
        PixelDetection {
            is_spread: true,
            regions: vec![(PageSide::Left, left), (PageSide::Right, right)],
        }
    } else {
        let main = match split.main {
            MainSide::Left => left,
            MainSide::Right => right,
        };
        PixelDetection {
            is_spread: false,
            regions: vec![(PageSide::Single, main)],
        }
    }
}

/// Width at which an outline is searched for a gutter.
const SPLIT_WIDTH: f32 = 320.0;

/// Width at which the paper mask is segmented: the outline only needs ~0.5% precision, and
/// morphology + labeling dominate detection time.
const OUTLINE_WIDTH: u32 = 240;

fn outline_at_half_resolution(
    small: &GrayImage,
    config: &AnalyzerConfig,
) -> Option<(Corners, bool)> {
    let mini = downscale(small, OUTLINE_WIDTH);
    let (sx, sy) = (
        small.width as f32 / mini.width.max(1) as f32,
        small.height as f32 / mini.height.max(1) as f32,
    );
    page_outline(&mini, config)
        .map(|(corners, merged)| (corners.map(|(x, y)| (x * sx, y * sy)), merged))
}

/// Bright-paper outline: Otsu → close → open → largest component(s) → 4-corner fit.
///
/// Returns the corners and whether two separate page components were merged (a spread whose
/// gutter splits the paper mask). `None` when no page-sized bright region exists or it fills
/// the whole frame.
fn page_outline(small: &GrayImage, config: &AnalyzerConfig) -> Option<(Corners, bool)> {
    let (w, h) = (small.width as usize, small.height as usize);
    if w < 16 || h < 16 {
        return None;
    }
    let threshold = otsu(&histogram(&small.data));
    let mask: Vec<u8> = small
        .data
        .iter()
        .map(|&p| u8::from(p > threshold))
        .collect();
    let r = (w / 60).max(2);
    let closed = erode(&dilate(&mask, w, h, r), w, h, r);
    let ro = (w / 160).max(1);
    let opened = dilate(&erode(&closed, w, h, ro), w, h, ro);
    let labels = label_components(&opened, w, h, false);
    let min_area = config.min_page_area * (w * h) as f32;
    let (best_index, best) = labels
        .components
        .iter()
        .enumerate()
        .max_by_key(|(_, c)| c.area)?;
    if (best.area as f32) < min_area {
        return None;
    }
    let mut selected = vec![false; labels.components.len()];
    selected[best_index] = true;
    let partner = labels
        .components
        .iter()
        .enumerate()
        .filter(|&(i, c)| {
            i != best_index
                && c.area as f32 >= best.area as f32 * 0.35
                && vertical_overlap(c, best) >= 0.6
                && horizontal_gap(c, best) <= w as f32 * 0.08
        })
        .max_by_key(|(_, c)| c.area);
    let merged = partner.is_some();
    let mut bbox = *best;
    if let Some((i, c)) = partner {
        selected[i] = true;
        bbox.min_x = bbox.min_x.min(c.min_x);
        bbox.max_x = bbox.max_x.max(c.max_x);
        bbox.min_y = bbox.min_y.min(c.min_y);
        bbox.max_y = bbox.max_y.max(c.max_y);
    }
    if bbox.width() as f32 >= w as f32 * 0.97 && bbox.height() as f32 >= h as f32 * 0.97 {
        return None;
    }
    let points = boundary_points(&labels, &selected, w, h);
    Some((fit_quad(&points), merged))
}

fn vertical_overlap(a: &Component, b: &Component) -> f32 {
    let top = a.min_y.max(b.min_y) as f32;
    let bottom = (a.max_y.min(b.max_y) + 1) as f32;
    (bottom - top).max(0.0) / a.height().min(b.height()) as f32
}

const fn horizontal_gap(a: &Component, b: &Component) -> f32 {
    if a.max_x < b.min_x {
        (b.min_x - a.max_x) as f32
    } else if b.max_x < a.min_x {
        (a.min_x - b.max_x) as f32
    } else {
        0.0
    }
}

/// Outer edge samples of the selected components: per-row left/right and per-column top/bottom
/// extremes, in continuous pixel coordinates.
fn boundary_points(labels: &Labels, selected: &[bool], w: usize, h: usize) -> Vec<(f32, f32)> {
    let mut col_min = vec![u32::MAX; w];
    let mut col_max = vec![0u32; w];
    let mut points = Vec::with_capacity(2 * (w + h));
    for (y, row) in labels.labels.chunks_exact(w).take(h).enumerate() {
        let (mut first, mut last) = (usize::MAX, 0);
        for (x, &label) in row.iter().enumerate() {
            if label == 0 || !selected[label as usize - 1] {
                continue;
            }
            first = first.min(x);
            last = x;
            col_min[x] = col_min[x].min(y as u32);
            col_max[x] = y as u32;
        }
        if first != usize::MAX {
            let cy = y as f32 + 0.5;
            points.push((first as f32, cy));
            points.push((last as f32 + 1.0, cy));
        }
    }
    for x in 0..w {
        if col_min[x] != u32::MAX {
            let cx = x as f32 + 0.5;
            points.push((cx, col_min[x] as f32));
            points.push((cx, col_max[x] as f32 + 1.0));
        }
    }
    points
}

#[derive(Clone, Copy)]
struct Line {
    point: (f32, f32),
    dir: (f32, f32),
}

/// Four corners from diagonal extreme points, refined by fitting a line to each side.
fn fit_quad(points: &[(f32, f32)]) -> Corners {
    let extreme = |key: &dyn Fn(&(f32, f32)) -> f32| {
        points
            .iter()
            .copied()
            .max_by(|a, b| key(a).total_cmp(&key(b)))
            .unwrap_or((0.0, 0.0))
    };
    let initial = [
        extreme(&|p| -(p.0 + p.1)),
        extreme(&|p| p.0 - p.1),
        extreme(&|p| p.0 + p.1),
        extreme(&|p| p.1 - p.0),
    ];
    let lines: Vec<Option<Line>> = (0..4)
        .map(|k| fit_side(points, initial[k], initial[(k + 1) % 4]))
        .collect();
    let diag = (initial[0].0 - initial[2].0).hypot(initial[0].1 - initial[2].1);
    let mut corners = initial;
    for k in 0..4 {
        if let (Some(prev), Some(next)) = (lines[(k + 3) % 4], lines[k])
            && let Some(p) = intersect(prev, next)
            && (p.0 - initial[k].0).hypot(p.1 - initial[k].1) <= diag * 0.06
        {
            corners[k] = p;
        }
    }
    corners
}

/// Total-least-squares line through the boundary points near the side `a → b`.
fn fit_side(points: &[(f32, f32)], a: (f32, f32), b: (f32, f32)) -> Option<Line> {
    let len = (b.0 - a.0).hypot(b.1 - a.1);
    if len < 4.0 {
        return None;
    }
    let d = ((b.0 - a.0) / len, (b.1 - a.1) / len);
    let tolerance = (0.03 * len).max(2.0);
    let inliers: Vec<(f32, f32)> = points
        .iter()
        .copied()
        .filter(|p| {
            let (px, py) = (p.0 - a.0, p.1 - a.1);
            let t = (px * d.0 + py * d.1) / len;
            let dist = (-px * d.1 + py * d.0).abs();
            (0.12..=0.88).contains(&t) && dist <= tolerance
        })
        .collect();
    if inliers.len() < 6 {
        return None;
    }
    let n = inliers.len() as f32;
    let cx = inliers.iter().map(|p| p.0).sum::<f32>() / n;
    let cy = inliers.iter().map(|p| p.1).sum::<f32>() / n;
    let (mut sxx, mut sxy, mut syy) = (0.0f32, 0.0f32, 0.0f32);
    for p in &inliers {
        let (dx, dy) = (p.0 - cx, p.1 - cy);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let angle = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    Some(Line {
        point: (cx, cy),
        dir: (angle.cos(), angle.sin()),
    })
}

fn intersect(l1: Line, l2: Line) -> Option<(f32, f32)> {
    let cross = l1.dir.0 * l2.dir.1 - l1.dir.1 * l2.dir.0;
    if cross.abs() < 1e-4 {
        return None;
    }
    let (dx, dy) = (l2.point.0 - l1.point.0, l2.point.1 - l1.point.1);
    let t = (dx * l2.dir.1 - dy * l2.dir.0) / cross;
    Some((l1.point.0 + t * l1.dir.0, l1.point.1 + t * l1.dir.1))
}

/// Fallback outline when no page edge is visible: the padded bounding box of text-like
/// components (robust 2nd/98th percentiles), or the frame inset by 2% when there is no text.
fn text_block_outline(small: &GrayImage) -> Corners {
    let (w, h) = (small.width as usize, small.height as usize);
    let (wf, hf) = (w as f32, h as f32);
    let inset = |fx: f32, fy: f32| -> Corners {
        [
            (fx * wf, fy * hf),
            ((1.0 - fx) * wf, fy * hf),
            ((1.0 - fx) * wf, (1.0 - fy) * hf),
            (fx * wf, (1.0 - fy) * hf),
        ]
    };
    if w < 16 || h < 16 {
        return inset(0.02, 0.02);
    }
    let ink = ink_mask(small, ink_half_window(w, h));
    let labels = label_components(&ink, w, h, true);
    let max_height = ((hf * 0.08) as u32).max(3);
    let text: Vec<&Component> = labels
        .components
        .iter()
        .filter(|c| {
            c.area >= 3
                && c.height() <= max_height
                && (c.width() as usize) <= w / 2
                && !c.touches_border(w, h)
        })
        .collect();
    if text.len() < 8 {
        return inset(0.02, 0.02);
    }
    let robust = |mut values: Vec<u32>, low: bool| {
        values.sort_unstable();
        let index = if low {
            values.len() / 50
        } else {
            values.len() - 1 - values.len() / 50
        };
        values[index] as f32
    };
    let (pad_x, pad_y) = (wf * 0.02, hf * 0.02);
    let left = (robust(text.iter().map(|c| c.min_x).collect(), true) - pad_x).max(0.0);
    let right = (robust(text.iter().map(|c| c.max_x + 1).collect(), false) + pad_x).min(wf);
    let top = (robust(text.iter().map(|c| c.min_y).collect(), true) - pad_y).max(0.0);
    let bottom = (robust(text.iter().map(|c| c.max_y + 1).collect(), false) + pad_y).min(hf);
    [(left, top), (right, top), (right, bottom), (left, bottom)]
}

fn smooth(values: &[f32], radius: usize) -> Vec<f32> {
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

/// Centre of the positions in `[lo, hi)` whose value is within `tolerance` of the minimum.
fn valley_center(profile: &[f32], lo: usize, hi: usize, tolerance: f32) -> (f32, f32) {
    let window = &profile[lo..hi.max(lo + 1).min(profile.len())];
    let min = window.iter().copied().fold(f32::INFINITY, f32::min);
    let (mut sum, mut count) = (0.0f32, 0.0f32);
    for (i, &v) in window.iter().enumerate() {
        if v <= min + tolerance {
            sum += (lo + i) as f32;
            count += 1.0;
        }
    }
    (sum / count.max(1.0), min)
}

fn band_mean(profile: &[f32], ranges: &[(usize, usize)]) -> f32 {
    let (mut sum, mut count) = (0.0, 0usize);
    for &(a, b) in ranges {
        sum += profile[a..b].iter().sum::<f32>();
        count += b - a;
    }
    sum / count.max(1) as f32
}

/// Column profiles of a rectified outline: brightness and ink, per top/bottom half.
struct Profiles {
    bright: [Vec<f32>; 2],
    ink: [Vec<f32>; 2],
}

fn column_profiles(rect: &GrayImage) -> Profiles {
    let (w, h) = (rect.width as usize, rect.height as usize);
    let ink = ink_mask(rect, ink_half_window(w, h));
    let half = h / 2;
    let mut bright = [vec![0u32; w], vec![0u32; w]];
    let mut ink_count = [vec![0u32; w], vec![0u32; w]];
    for (y, (row, ink_row)) in rect
        .data
        .chunks_exact(w)
        .zip(ink.chunks_exact(w))
        .enumerate()
    {
        let k = usize::from(y >= half);
        for x in 0..w {
            bright[k][x] += u32::from(row[x]);
            ink_count[k][x] += u32::from(ink_row[x]);
        }
    }
    let rows = [half.max(1) as f32, (h - half).max(1) as f32];
    Profiles {
        bright: [0, 1].map(|k| bright[k].iter().map(|&s| s as f32 / rows[k]).collect()),
        ink: [0, 1].map(|k| ink_count[k].iter().map(|&s| s as f32).collect()),
    }
}

/// Looks for a book gutter near the middle of the outline: a shading valley in the column
/// brightness profile or a text-free band in the column ink profile.
///
/// Returns the gutter position (fraction of the outline width) at the top and bottom edge.
fn find_gutter(rect: &GrayImage, config: &AnalyzerConfig) -> Option<(f32, f32)> {
    let (rw, rh) = (rect.width as usize, rect.height as usize);
    let profiles = column_profiles(rect);
    let combine = |p: &[Vec<f32>; 2], average: bool| -> Vec<f32> {
        p[0].iter()
            .zip(&p[1])
            .map(|(a, b)| if average { (a + b) / 2.0 } else { a + b })
            .collect::<Vec<f32>>()
    };
    let bright_radius = (rw / 100).max(1);
    let ink_radius = (rw / 40).max(2);
    let bright = smooth(&combine(&profiles.bright, true), bright_radius);
    let ink = smooth(&combine(&profiles.ink, false), ink_radius);
    let pct = |p: usize| rw * p / 100;
    let band = (pct(38), pct(62));
    let sides = [(pct(12), pct(32)), (pct(68), pct(88))];

    // A gutter is a valley below *both* side bands (a ragged text edge only darkens one side).
    let bright_ref = band_mean(&bright, &sides[..1]).min(band_mean(&bright, &sides[1..]));
    let (bright_center, bright_min) = valley_center(&bright, band.0, band.1, 1.5);
    let shading = bright_ref - bright_min >= config.gutter_min_shading;
    let ink_side = band_mean(&ink, &sides[..1]).min(band_mean(&ink, &sides[1..]));
    let (ink_center, ink_min) = valley_center(&ink, band.0, band.1, 0.5 + 0.05 * ink_side);
    let gap = ink_side >= 0.02 * rh as f32 && ink_min <= 0.2 * ink_side;
    log::trace!(
        "vision.detect.gutter shading={:.1} ink_side={ink_side:.1} ink_min={ink_min:.1}",
        bright_ref - bright_min
    );
    if !shading && !gap {
        return None;
    }
    let center = if shading { bright_center } else { ink_center };
    let win = (rw / 20).max(3);
    let lo = (center as usize).saturating_sub(win);
    let hi = (center as usize + win + 1).min(rw);
    let per_half = |k: usize| {
        let (profile, tolerance) = if shading {
            (smooth(&profiles.bright[k], bright_radius), 1.5)
        } else {
            let p = smooth(&profiles.ink[k], ink_radius);
            (p, 0.5 + 0.05 * ink_side / 2.0)
        };
        valley_center(&profile, lo, hi, tolerance).0
    };
    let (top, bottom) = (per_half(0), per_half(1));
    let width = rw as f32;
    Some(((top + 0.5) / width, (bottom + 0.5) / width))
}

/// Number of text lines whose letters are cut off by the left and the right side of `quad`.
///
/// `quad` is normalized to `image`; measured at analysis resolution. Printed letters straddling
/// a side mean the region clips the start or end of those lines.
#[must_use]
pub fn cut_text_lines(image: &GrayImage, quad: &Quad) -> (usize, usize) {
    let [left, right] = check_edges(image, quad);
    (left.cut_lines, right.cut_lines)
}

/// How the left and the right side of `quad` (normalized to `image`) meet the text.
///
/// Measured at analysis resolution: cut letters, the paper margin left beyond the text, and
/// whether the facing page's text sits inside the region before the gutter.
#[must_use]
pub fn check_edges(image: &GrayImage, quad: &Quad) -> [SideCheck; 2] {
    let small = downscale(image, AnalyzerConfig::default().analysis_width);
    let corners = to_pixels(quad, &small);
    [
        check_side(&small, &corners, Side::Left),
        check_side(&small, &corners, Side::Right),
    ]
}
