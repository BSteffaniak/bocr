//! Camera displacement between consecutive analysis frames.
//!
//! A plain frame difference is useless for "is the phone steady?": on a page
//! of text, a 2 px hand tremor changes most pixels near glyph edges and reads
//! as large motion. Instead the translation between frames is estimated by
//! aligning their row and column brightness profiles (integral projections),
//! and what remains after compensating it is the scene change (a page being
//! turned, a hand moving in).

// Pixel math: image dimensions are far below 2^24, so the int/float conversions here cannot
// lose meaningful precision.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use bocr_vision_models::GrayImage;

/// Displacement of the current frame relative to the previous one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shift {
    /// Horizontal displacement in pixels of the compared images.
    pub dx: f32,
    /// Vertical displacement in pixels of the compared images.
    pub dy: f32,
    /// Mean absolute luminance difference (0-255) after compensating the
    /// displacement: how much the scene itself changed.
    pub change: f32,
}

/// Cost added per pixel of candidate shift, so that periodic text lines (whose
/// profile repeats every line pitch) resolve to the smallest plausible shift.
const SHIFT_PENALTY: f32 = 0.02;

/// Estimates the translation from `previous` to `current` (same size), up to
/// `max_shift` pixels per axis; larger motion saturates at `max_shift`.
#[must_use]
pub fn estimate_shift(previous: &GrayImage, current: &GrayImage, max_shift: usize) -> Shift {
    if previous.width != current.width || previous.height != current.height {
        return Shift::default();
    }
    let (w, h) = (current.width as usize, current.height as usize);
    if w < 8 || h < 8 {
        return Shift::default();
    }
    let (prev_rows, prev_cols) = profiles(previous);
    let (cur_rows, cur_cols) = profiles(current);
    let dy = align_profiles(&prev_rows, &cur_rows, max_shift.min(h / 4));
    let dx = align_profiles(&prev_cols, &cur_cols, max_shift.min(w / 4));
    let change = residual(previous, current, dx.round() as isize, dy.round() as isize);
    Shift { dx, dy, change }
}

/// Mean brightness of every row and every column, each centred on its mean.
fn profiles(image: &GrayImage) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (image.width as usize, image.height as usize);
    let mut rows = vec![0.0_f32; h];
    let mut cols = vec![0.0_f32; w];
    for (y, row) in image.data.chunks_exact(w).enumerate() {
        let mut sum = 0_u32;
        for (x, &value) in row.iter().enumerate() {
            sum += u32::from(value);
            cols[x] += f32::from(value);
        }
        rows[y] = sum as f32 / w as f32;
    }
    for value in &mut cols {
        *value /= h as f32;
    }
    center(&mut rows);
    center(&mut cols);
    (rows, cols)
}

fn center(values: &mut [f32]) {
    let mean = values.iter().sum::<f32>() / values.len().max(1) as f32;
    for value in values {
        *value -= mean;
    }
}

/// Mean absolute difference of `b` shifted by `shift` against `a`, over the overlap.
fn profile_cost(a: &[f32], b: &[f32], shift: isize) -> f32 {
    let n = a.len() as isize;
    let (start, end) = (shift.max(0), (n + shift).min(n));
    if end - start < n / 2 {
        return f32::INFINITY;
    }
    let mut sum = 0.0;
    for i in start..end {
        sum += (b[i as usize] - a[(i - shift) as usize]).abs();
    }
    sum / (end - start) as f32
}

/// The shift (sub-pixel) of `current` relative to `previous` minimizing the
/// profile difference.
fn align_profiles(previous: &[f32], current: &[f32], max_shift: usize) -> f32 {
    let max = max_shift as isize;
    let costs: Vec<f32> = (-max..=max)
        .map(|shift| {
            SHIFT_PENALTY.mul_add(
                shift.unsigned_abs() as f32,
                profile_cost(previous, current, shift),
            )
        })
        .collect();
    let Some((best, _)) = costs.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)) else {
        return 0.0;
    };
    let mut shift = best as f32 - max as f32;
    // Parabolic refinement between the neighbours.
    if best > 0 && best + 1 < costs.len() {
        let (left, mid, right) = (costs[best - 1], costs[best], costs[best + 1]);
        let curvature = 2.0f32.mul_add(-mid, left) + right;
        if curvature > f32::EPSILON && left.is_finite() && right.is_finite() {
            shift += (0.5 * (left - right) / curvature).clamp(-0.5, 0.5);
        }
    }
    shift
}

/// Mean absolute difference between `previous` moved by (`dx`, `dy`) and
/// `current`, sampling every second pixel of the overlap.
fn residual(previous: &GrayImage, current: &GrayImage, dx: isize, dy: isize) -> f32 {
    let (w, h) = (current.width as isize, current.height as isize);
    let (x0, x1) = (dx.max(0), (w + dx).min(w));
    let (y0, y1) = (dy.max(0), (h + dy).min(h));
    let (mut sum, mut count) = (0_u64, 0_u64);
    for y in (y0..y1).step_by(2) {
        let cur_row = (y * w) as usize;
        let prev_row = ((y - dy) * w) as usize;
        for x in (x0..x1).step_by(2) {
            let a = previous.data[prev_row + (x - dx) as usize];
            let b = current.data[cur_row + x as usize];
            sum += u64::from(a.abs_diff(b));
            count += 1;
        }
    }
    if count == 0 {
        255.0
    } else {
        sum as f32 / count as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page-like image: text-line bands with ragged ends and paragraph gaps.
    fn page(width: u32, height: u32, ox: i32, oy: i32) -> GrayImage {
        let mut image = GrayImage::filled(width, height, 60);
        for y in 0..height as i32 {
            for x in 0..width as i32 {
                let (px, py) = (x - ox, y - oy);
                let on_page = (40..440).contains(&px) && (20..250).contains(&py);
                let value = if on_page {
                    let line = (py - 30) / 9;
                    let in_band = (py - 30).rem_euclid(9) < 4 && (30..240).contains(&py);
                    let line_end = 420 - (line * 37).rem_euclid(90);
                    let word = (px / 7 + line).rem_euclid(6) != 0;
                    if in_band && px > 60 && px < line_end && word && line % 7 != 6 {
                        40
                    } else {
                        215
                    }
                } else {
                    60
                };
                image.data[(y as u32 * width + x as u32) as usize] = value;
            }
        }
        image
    }

    #[test]
    fn measures_small_translations() {
        let base = page(480, 270, 0, 0);
        for (ox, oy) in [(0, 0), (1, 0), (0, 2), (3, -2), (-5, 4), (9, 7)] {
            let moved = page(480, 270, ox, oy);
            let shift = estimate_shift(&base, &moved, 16);
            assert!(
                (shift.dx - ox as f32).abs() < 0.6 && (shift.dy - oy as f32).abs() < 0.6,
                "({ox},{oy}) -> {shift:?}"
            );
            assert!(shift.change < 3.0, "({ox},{oy}) change {}", shift.change);
        }
    }

    #[test]
    fn scene_change_shows_as_change_not_shift() {
        let base = page(480, 270, 0, 0);
        let mut turned = page(480, 270, 0, 0);
        // A hand covering the lower half.
        for value in &mut turned.data[480 * 135..] {
            *value = 90;
        }
        let shift = estimate_shift(&base, &turned, 16);
        assert!(shift.change > 20.0, "{shift:?}");
    }
}
