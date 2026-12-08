//! Per-region quality measurements and the content fingerprint.

// Pixel math: counts and coordinates are bounded by image dimensions (far below 2^24), so the
// int/float conversions here cannot lose meaningful precision.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use bocr_vision_models::{FrameMetrics, GrayImage};

use crate::imaging::{Integral, histogram, label_components, percentile, resize_area};

/// Pixels at or above this value count as clipped highlights (glare).
pub const GLARE_LEVEL: u8 = 250;

/// A pixel is ink when it is darker than this percentage of its local mean.
const INK_PERCENT_OF_LOCAL_MEAN: u64 = 88;

/// A pixel belongs to an occluder candidate when darker than this percentage of the paper level.
const OCCLUDER_PERCENT_OF_PAPER: u32 = 70;

/// Text-like components are at most this fraction of the region height tall.
const MAX_TEXT_HEIGHT_FRACTION: f32 = 0.08;

/// Which edge of a region is the book gutter (shading there is not an occlusion).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GutterEdge {
    None,
    Left,
    Right,
}

/// Measurements of one rectified region.
#[derive(Clone, Copy, Debug, Default)]
pub struct RegionStats {
    /// `motion` is 0 and `clipped` false; text height is in the region's pixels.
    pub metrics: FrameMetrics,
    /// Number of text-like components found.
    pub text_components: usize,
    /// Difference hash of the ink layout.
    pub fingerprint: u64,
}

/// Number of differing bits between two fingerprints.
#[must_use]
pub const fn hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Quality metrics of a (rectified) page region, without motion and with `clipped = false`.
///
/// `text_height_px` is the median height of text-like dark components (approximately the
/// x-height, slightly larger at low resolution where letters merge into word blobs), in pixels
/// of `image`.
#[must_use]
pub fn region_metrics(image: &GrayImage) -> FrameMetrics {
    analyze_region(image, GutterEdge::None).metrics
}

/// Local-mean window half size used for ink detection in a `w x h` region.
pub fn ink_half_window(w: usize, h: usize) -> usize {
    (w.min(h) / 30).clamp(3, 40)
}

/// Adaptive-threshold ink mask (1 = darker than 88% of the local mean).
pub fn ink_mask(image: &GrayImage, half_window: usize) -> Vec<u8> {
    let (w, h) = (image.width as usize, image.height as usize);
    let integral = Integral::new(&image.data, w, h);
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(half_window), (y + half_window + 1).min(h));
        let row = &image.data[y * w..(y + 1) * w];
        let out_row = &mut out[y * w..(y + 1) * w];
        for (x, (value, out_value)) in row.iter().zip(out_row.iter_mut()).enumerate() {
            let (x0, x1) = (x.saturating_sub(half_window), (x + half_window + 1).min(w));
            let area = ((x1 - x0) * (y1 - y0)) as u64;
            let sum = u64::from(integral.sum(x0, y0, x1, y1));
            *out_value = u8::from(u64::from(*value) * 100 * area < sum * INK_PERCENT_OF_LOCAL_MEAN);
        }
    }
    out
}

struct TextAnalysis {
    count: usize,
    median_height: f32,
    cells: Vec<bool>,
    cell: usize,
    grid_w: usize,
    density: f32,
}

fn analyze_text(ink: &[u8], w: usize, h: usize, cell: usize) -> TextAnalysis {
    let labels = label_components(ink, w, h, true);
    let max_height = ((h as f32 * MAX_TEXT_HEIGHT_FRACTION) as u32).max(3);
    let max_width = (w as u32 * 9 / 10).max(1);
    let is_text: Vec<bool> = labels
        .components
        .iter()
        .map(|c| {
            c.area >= 3
                && c.height() <= max_height
                && c.width() <= max_width
                && !c.touches_border(w, h)
        })
        .collect();
    let mut heights: Vec<u32> = labels
        .components
        .iter()
        .zip(&is_text)
        .filter(|(_, text)| **text)
        .map(|(c, _)| c.height())
        .collect();
    let count = heights.len();
    let median_height = if count == 0 {
        0.0
    } else {
        let mid = count / 2;
        *heights.select_nth_unstable(mid).1 as f32
    };
    let (grid_w, grid_h) = (w.div_ceil(cell), h.div_ceil(cell));
    let mut cells = vec![false; grid_w * grid_h];
    for (y, row) in labels.labels.chunks_exact(w).enumerate() {
        let cell_row = (y / cell) * grid_w;
        for (x, &label) in row.iter().enumerate() {
            if label != 0 && is_text[label as usize - 1] {
                cells[cell_row + x / cell] = true;
            }
        }
    }
    let density = cells.iter().filter(|&&c| c).count() as f32 / cells.len().max(1) as f32;
    TextAnalysis {
        count,
        median_height,
        cells,
        cell,
        grid_w,
        density,
    }
}

/// Median height of text-like components and their count, in pixels of `image`.
pub fn text_height(image: &GrayImage, half_window: usize) -> (f32, usize) {
    let (w, h) = (image.width as usize, image.height as usize);
    if w < 8 || h < 8 {
        return (0.0, 0);
    }
    let ink = ink_mask(image, half_window);
    let text = analyze_text(&ink, w, h, (2 * half_window).max(4));
    (text.median_height, text.count)
}

/// Variance of the 4-neighbour Laplacian, over text cells when there are any.
fn laplacian_variance(image: &GrayImage, text: &TextAnalysis) -> f32 {
    let (w, h) = (image.width as usize, image.height as usize);
    let use_cells = text.cells.iter().any(|&c| c);
    let data = &image.data;
    let (mut sum, mut sum_sq, mut count) = (0i64, 0i64, 0i64);
    for y in 1..h.saturating_sub(1) {
        let cell_row = (y / text.cell) * text.grid_w;
        for x in 1..w - 1 {
            if use_cells && !text.cells[cell_row + x / text.cell] {
                continue;
            }
            let i = y * w + x;
            let lap = 4 * i64::from(data[i])
                - i64::from(data[i - 1])
                - i64::from(data[i + 1])
                - i64::from(data[i - w])
                - i64::from(data[i + w]);
            sum += lap;
            sum_sq += lap * lap;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum as f64 / count as f64;
    let mean_sq = sum_sq as f64 / count as f64;
    mean.mul_add(-mean, mean_sq).max(0.0) as f32
}

/// Fraction of the region covered by large dark blobs entering from a (non-gutter) border.
fn occlusion(image: &GrayImage, paper: u8, gutter: GutterEdge) -> f32 {
    let (w, h) = (image.width as usize, image.height as usize);
    let threshold = u32::from(paper) * OCCLUDER_PERCENT_OF_PAPER / 100;
    let mask: Vec<u8> = image
        .data
        .iter()
        .map(|&p| u8::from(u32::from(p) < threshold))
        .collect();
    let labels = label_components(&mask, w, h, true);
    let total = (w * h) as f32;
    let min_area = total * 0.02;
    let min_dim = w.min(h) as f32 * 0.10;
    let mut covered = 0u32;
    for c in &labels.components {
        let (cw, ch) = (c.width() as f32, c.height() as f32);
        if (c.area as f32) < min_area || cw.min(ch) < min_dim || c.area as f32 / (cw * ch) < 0.3 {
            continue;
        }
        let in_gutter_strip = match gutter {
            GutterEdge::None => false,
            GutterEdge::Left => (c.max_x as f32) <= w as f32 * 0.2,
            GutterEdge::Right => (c.min_x as f32) >= w as f32 * 0.8,
        };
        if in_gutter_strip {
            continue;
        }
        let left = c.min_x == 0 && gutter != GutterEdge::Left;
        let right = c.max_x as usize + 1 >= w && gutter != GutterEdge::Right;
        let top = c.min_y == 0;
        let bottom = c.max_y as usize + 1 >= h;
        if left || right || top || bottom {
            covered += c.area;
        }
    }
    covered as f32 / total
}

/// 64-bit difference hash of the ink layout (inset by 3% to ignore outline jitter).
fn ink_fingerprint(ink: &[u8], w: usize, h: usize) -> u64 {
    let (ix, iy) = (w * 3 / 100, h * 3 / 100);
    let (cw, ch) = (w - 2 * ix, h - 2 * iy);
    if cw < 9 || ch < 8 {
        return 0;
    }
    let mut crop = Vec::with_capacity(cw * ch);
    for row in ink.chunks_exact(w).skip(iy).take(ch) {
        crop.extend(row[ix..ix + cw].iter().map(|&v| v * 255));
    }
    dhash(&resize_area(
        &GrayImage::new(cw as u32, ch as u32, crop),
        9,
        8,
    ))
}

/// Difference hash of a 9x8 image: bit set where a pixel is darker than its right neighbour.
pub fn dhash(small: &GrayImage) -> u64 {
    let mut hash = 0u64;
    for row in small.data.as_chunks::<9>().0.iter().take(8) {
        for pair in row.windows(2) {
            hash = (hash << 1) | u64::from(pair[0] < pair[1]);
        }
    }
    hash
}

/// Histogram fraction taken as the ink level for the sharpness contrast.
const INK_PERCENTILE: f32 = 0.02;
/// Lower bound of the measured ink/paper contrast (blank or washed-out regions).
const MIN_CONTRAST: f32 = 24.0;
/// Contrast the sharpness is normalized to (dark print on light paper).
const REFERENCE_CONTRAST: f32 = 160.0;

/// Measures a rectified region.
pub fn analyze_region(image: &GrayImage, gutter: GutterEdge) -> RegionStats {
    let (w, h) = (image.width as usize, image.height as usize);
    if w < 8 || h < 8 {
        return RegionStats::default();
    }
    let total = (w * h) as f32;
    let hist = histogram(&image.data);
    let sum: u64 = hist
        .iter()
        .enumerate()
        .map(|(value, &count)| value as u64 * u64::from(count))
        .sum();
    let glare: u32 = hist[GLARE_LEVEL as usize..].iter().sum();
    let paper = percentile(&hist, 0.85);
    let half_window = ink_half_window(w, h);
    let ink = ink_mask(image, half_window);
    let text = analyze_text(&ink, w, h, (2 * half_window).max(4));
    let contrast =
        f32::from(paper.saturating_sub(percentile(&hist, INK_PERCENTILE))).max(MIN_CONTRAST);
    let metrics = FrameMetrics {
        // Scaled to a reference print contrast: the Laplacian variance grows with the square
        // of the ink/paper contrast, which varies with print, paper, light and exposure far
        // more than with focus.
        sharpness: laplacian_variance(image, &text) * (REFERENCE_CONTRAST / contrast).powi(2),
        motion: 0.0,
        glare_fraction: glare as f32 / total,
        brightness: sum as f32 / total,
        clipped: false,
        text_height_px: text.median_height,
        occlusion: occlusion(image, paper, gutter),
        text_density: text.density,
    };
    RegionStats {
        metrics,
        text_components: text.count,
        fingerprint: ink_fingerprint(&ink, w, h),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_page(width: u32, height: u32, glyph: u32) -> GrayImage {
        let mut image = GrayImage::filled(width, height, 210);
        let pitch = glyph * 2;
        for y in (height / 10..height * 9 / 10).step_by(pitch as usize) {
            for x in (width / 10..width * 9 / 10).step_by((glyph * 3) as usize) {
                for dy in 0..glyph {
                    for dx in 0..glyph * 2 {
                        if x + dx < width && y + dy < height {
                            image.data[((y + dy) * width + x + dx) as usize] = 40;
                        }
                    }
                }
            }
        }
        image
    }

    #[test]
    fn measures_text_height_and_density() {
        let metrics = region_metrics(&text_page(300, 400, 6));
        assert!((metrics.text_height_px - 6.0).abs() <= 1.0, "{metrics:?}");
        assert!(metrics.text_density > 0.3, "{metrics:?}");
        assert!(metrics.sharpness > 100.0, "{metrics:?}");
        assert!(metrics.occlusion < 0.01, "{metrics:?}");
    }

    #[test]
    fn blank_page_has_no_text() {
        let metrics = region_metrics(&GrayImage::filled(200, 300, 200));
        assert!(metrics.text_height_px.abs() < f32::EPSILON);
        assert!(metrics.text_density.abs() < f32::EPSILON);
    }

    #[test]
    fn hamming_counts_bits() {
        assert_eq!(hamming(0b1011, 0b0001), 2);
    }
}
