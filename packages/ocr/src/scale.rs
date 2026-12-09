//! Text-size measurement and resampling: Tesseract reads best at a known x-height, whatever
//! the photo's resolution or framing.

// Pixel math: image dimensions are far below 2^24, so int/float conversions are exact
// enough.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use bocr_vision_models::GrayImage;

/// Components shorter than this (pixels) are noise, not letters.
const MIN_GLYPH_HEIGHT: u32 = 4;
/// Fewest letter-sized components needed to trust an x-height estimate.
const MIN_GLYPHS: u32 = 40;
/// Pages are measured on a copy at most this many pixels wide (faster on large pages).
const MEASURE_MAX_WIDTH: u32 = 1400;

/// Otsu threshold of an image's histogram.
fn otsu(data: &[u8]) -> u8 {
    let mut histogram = [0_u64; 256];
    for &value in data {
        histogram[value as usize] += 1;
    }
    let total = data.len() as f64;
    let sum: f64 = histogram
        .iter()
        .enumerate()
        .map(|(value, count)| value as f64 * *count as f64)
        .sum();
    let (mut background, mut sum_background, mut best, mut threshold) = (0.0, 0.0, 0.0, 128_u8);
    for (value, count) in histogram.iter().enumerate() {
        background += *count as f64;
        if background == 0.0 {
            continue;
        }
        let foreground = total - background;
        if foreground == 0.0 {
            break;
        }
        sum_background = (value as f64).mul_add(*count as f64, sum_background);
        let mean_background = sum_background / background;
        let mean_foreground = (sum - sum_background) / foreground;
        let between = background * foreground * (mean_background - mean_foreground).powi(2);
        if between > best {
            best = between;
            threshold = value as u8;
        }
    }
    threshold
}

/// Resamples `image` to `width` x `height`: area averaging when shrinking, bilinear when
/// enlarging.
#[must_use]
pub fn resize(image: &GrayImage, width: u32, height: u32) -> GrayImage {
    let (width, height) = (width.max(1), height.max(1));
    let (sw, sh) = (image.width as usize, image.height as usize);
    if sw == 0 || sh == 0 {
        return GrayImage::filled(width, height, 255);
    }
    let (fx, fy) = (sw as f32 / width as f32, sh as f32 / height as f32);
    let mut out = Vec::with_capacity(width as usize * height as usize);
    if fx >= 1.0 && fy >= 1.0 {
        for y in 0..height as usize {
            let y0 = (y as f32 * fy) as usize;
            let y1 = (((y + 1) as f32 * fy) as usize).clamp(y0 + 1, sh);
            for x in 0..width as usize {
                let x0 = (x as f32 * fx) as usize;
                let x1 = (((x + 1) as f32 * fx) as usize).clamp(x0 + 1, sw);
                let mut sum = 0_u32;
                for row in y0..y1 {
                    sum += image.data[row * sw + x0..row * sw + x1]
                        .iter()
                        .map(|v| u32::from(*v))
                        .sum::<u32>();
                }
                let count = ((y1 - y0) * (x1 - x0)) as u32;
                out.push(((sum + count / 2) / count) as u8);
            }
        }
    } else {
        for y in 0..height as usize {
            let sy = (y as f32 + 0.5)
                .mul_add(fy, -0.5)
                .clamp(0.0, (sh - 1) as f32);
            let (y0, ty) = (sy as usize, sy.fract());
            let y1 = (y0 + 1).min(sh - 1);
            for x in 0..width as usize {
                let sx = (x as f32 + 0.5)
                    .mul_add(fx, -0.5)
                    .clamp(0.0, (sw - 1) as f32);
                let (x0, tx) = (sx as usize, sx.fract());
                let x1 = (x0 + 1).min(sw - 1);
                let p = |xx: usize, yy: usize| f32::from(image.data[yy * sw + xx]);
                let top = (p(x1, y0) - p(x0, y0)).mul_add(tx, p(x0, y0));
                let bottom = (p(x1, y1) - p(x0, y1)).mul_add(tx, p(x0, y1));
                out.push((bottom - top).mul_add(ty, top).round().clamp(0.0, 255.0) as u8);
            }
        }
    }
    GrayImage::new(width, height, out)
}

/// Estimated body-text x-height in pixels: the most common height of letter-sized connected
/// ink components (lowercase letters without ascenders or descenders dominate prose).
///
/// Returns `None` when the image holds too little text to tell.
#[must_use]
pub fn estimate_x_height(image: &GrayImage) -> Option<f32> {
    if image.width == 0 || image.height == 0 {
        return None;
    }
    let factor = (image.width as f32 / MEASURE_MAX_WIDTH as f32).max(1.0);
    let small;
    let measured = if factor > 1.0 {
        small = resize(
            image,
            (image.width as f32 / factor).round() as u32,
            (image.height as f32 / factor).round() as u32,
        );
        &small
    } else {
        image
    };
    let heights = component_heights(measured);
    let max_height = (measured.height / 8).max(MIN_GLYPH_HEIGHT + 1) as usize;
    let mut histogram = vec![0_u32; max_height + 2];
    for height in heights {
        if (MIN_GLYPH_HEIGHT as usize..=max_height).contains(&(height as usize)) {
            histogram[height as usize] += 1;
        }
    }
    // Smoothed mode (neighbours weigh half), refined by the weighted mean around it.
    let smoothed = |h: usize| {
        2 * histogram[h]
            + histogram.get(h.wrapping_sub(1)).copied().unwrap_or(0)
            + histogram.get(h + 1).copied().unwrap_or(0)
    };
    let mode = (MIN_GLYPH_HEIGHT as usize..=max_height).max_by_key(|h| (smoothed(*h), *h))?;
    let window = mode.saturating_sub(1)..=(mode + 1).min(max_height);
    let count: u32 = window.clone().map(|h| histogram[h]).sum();
    if count < MIN_GLYPHS {
        return None;
    }
    let mean = window.map(|h| h as f32 * histogram[h] as f32).sum::<f32>() / count as f32;
    Some(mean * factor)
}

/// Heights of the 8-connected dark components of `image` (Otsu threshold).
fn component_heights(image: &GrayImage) -> Vec<u32> {
    let (w, h) = (image.width as usize, image.height as usize);
    let threshold = otsu(&image.data);
    let mut ink: Vec<bool> = image.data.iter().map(|v| *v <= threshold).collect();
    // A page is mostly paper; if "ink" dominates the threshold split something else.
    if ink.iter().filter(|v| **v).count() * 2 > ink.len() {
        return Vec::new();
    }
    let mut heights = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !ink[start] {
            continue;
        }
        ink[start] = false;
        stack.push(start);
        let (mut top, mut bottom) = (start / w, start / w);
        while let Some(index) = stack.pop() {
            let (x, y) = (index % w, index / w);
            top = top.min(y);
            bottom = bottom.max(y);
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let neighbour = ny * w + nx;
                    if ink[neighbour] {
                        ink[neighbour] = false;
                        stack.push(neighbour);
                    }
                }
            }
        }
        heights.push((bottom - top + 1) as u32);
    }
    heights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_keeps_flat_images_flat() {
        let image = GrayImage::filled(10, 6, 200);
        for (w, h) in [(5, 3), (20, 12), (7, 9)] {
            let out = resize(&image, w, h);
            assert_eq!((out.width, out.height), (w, h));
            assert!(out.data.iter().all(|v| *v == 200));
        }
    }

    #[test]
    fn blank_page_has_no_x_height() {
        assert_eq!(estimate_x_height(&GrayImage::filled(400, 600, 255)), None);
    }

    #[cfg(feature = "testing")]
    #[test]
    fn measures_rendered_x_height() {
        use crate::testing::{SAMPLE_PROSE, SyntheticPage};
        for ppi in [150_u32, 300, 450] {
            let page = SyntheticPage::novel(ppi).with_body(SAMPLE_PROSE).render();
            // DejaVu Serif x-height is 0.519 em; body text is 11 pt.
            let expected = 0.519 * 11.0 / 72.0 * ppi as f32;
            let measured = estimate_x_height(&page).unwrap();
            assert!(
                (measured - expected).abs() <= expected.mul_add(0.12, 1.0),
                "ppi {ppi}: measured {measured}, expected {expected}"
            );
        }
    }
}
