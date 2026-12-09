//! Whether a page's text runs off the frame.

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
use crate::imaging::{Integral, label_components};
use crate::metrics::{ink_half_window, ink_mask};

/// Text-like components near the frame border needed to call the text cut off (a few can be
/// specks, finger creases or the engraving on a ring).
const MIN_CLIPPED_COMPONENTS: usize = 5;

/// Printed text reaches below this percentage of the local mean brightness.
const PRINT_PERCENT: u64 = 72;

/// Minimum extent of those components along the border, as a fraction of the page's extent.
const MIN_CLIPPED_SPAN: f32 = 0.25;

/// Whether text of the page `corners` (pixels of `image`) lies within `margin` (fraction of
/// the frame size) of the frame border, i.e. the page's text runs off the frame.
///
/// Paper reaching the border is not enough: a page held close often fills the frame with its
/// margins, and a neighbouring page or the book edge is no reason to move back.
pub fn text_clipped(image: &GrayImage, corners: &Corners, margin: f32) -> bool {
    let (w, h) = (image.width as usize, image.height as usize);
    if w < 16 || h < 16 {
        return false;
    }
    let (mx, my) = ((margin * w as f32).max(1.0), (margin * h as f32).max(1.0));
    let xs = corners.map(|c| c.0);
    let ys = corners.map(|c| c.1);
    let min = |v: [f32; 4]| v.iter().copied().fold(f32::INFINITY, f32::min);
    let max = |v: [f32; 4]| v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (x0, x1) = (min(xs).max(0.0), max(xs).min(w as f32));
    let (y0, y1) = (min(ys).max(0.0), max(ys).min(h as f32));
    let near = [x0 <= mx, y0 <= my, x1 >= w as f32 - mx, y1 >= h as f32 - my];
    if !near.iter().any(|&n| n) {
        return false;
    }
    let max_height = ((h as f32 * 0.03) as u32).max(3);
    let half_window = ink_half_window(w, h);
    // Only strips along the frame borders the page reaches are examined (cheap per frame).
    let depth = 2 * max_height as usize + half_window;
    let (bx, by) = (mx.ceil() as usize + depth, my.ceil() as usize + depth);
    let (xa, xb) = (x0 as usize, (x1.ceil() as usize).min(w));
    let (ya, yb) = (y0 as usize, (y1.ceil() as usize).min(h));
    let strips = [
        (0, ya, bx.min(w), yb),
        (xa, 0, xb, by.min(h)),
        (w.saturating_sub(bx), ya, w, yb),
        (xa, h.saturating_sub(by), xb, h),
    ];
    let spans = [y1 - y0, x1 - x0];
    (0..4).filter(|&k| near[k]).any(|k| {
        let (count, lo, hi) = border_text(image, strips[k], k, (mx, my), corners, max_height);
        log::trace!(
            "vision.clip.border side={k} count={count} span={:.0}",
            hi - lo
        );
        count >= MIN_CLIPPED_COMPONENTS && hi - lo >= MIN_CLIPPED_SPAN * spans[k % 2]
    })
}

/// Printed text components in the strip `(x0, y0, x1, y1)` that touch frame border `side`
/// (0 left, 1 top, 2 right, 3 bottom) and lie inside the page: their count and their extent
/// along the border.
fn border_text(
    image: &GrayImage,
    (sx0, sy0, sx1, sy1): (usize, usize, usize, usize),
    side: usize,
    (mx, my): (f32, f32),
    corners: &Corners,
    max_height: u32,
) -> (usize, f32, f32) {
    let (frame_w, frame_h) = (image.width as usize, image.height as usize);
    let (cw, ch) = (sx1.saturating_sub(sx0), sy1.saturating_sub(sy0));
    if cw < 4 || ch < 4 {
        return (0, 0.0, 0.0);
    }
    let mut crop = Vec::with_capacity(cw * ch);
    for row in image.data.chunks_exact(frame_w).skip(sy0).take(ch) {
        crop.extend_from_slice(&row[sx0..sx1]);
    }
    let crop = GrayImage::new(cw as u32, ch as u32, crop);
    let half_window = ink_half_window(frame_w, frame_h);
    let ink = ink_mask(&crop, half_window);
    let labels = label_components(&ink, cw, ch, true);
    // Printed text is much darker than the paper around it; finger creases, shadows and
    // a hand's outline barely are.
    let mut darkest = vec![(u8::MAX, 0usize); labels.components.len()];
    for (i, (&label, &value)) in labels.labels.iter().zip(&crop.data).enumerate() {
        if label != 0 && value < darkest[label as usize - 1].0 {
            darkest[label as usize - 1] = (value, i);
        }
    }
    let integral = Integral::new(&crop.data, cw, ch);
    let printed = |index: usize| {
        let (value, i) = darkest[index];
        let (x, y) = (i % cw, i / cw);
        let (x0, x1) = (x.saturating_sub(half_window), (x + half_window + 1).min(cw));
        let (y0, y1) = (y.saturating_sub(half_window), (y + half_window + 1).min(ch));
        let area = ((x1 - x0) * (y1 - y0)) as u64;
        u64::from(value) * 100 * area <= u64::from(integral.sum(x0, y0, x1, y1)) * PRINT_PERCENT
    };
    let max_width = (frame_w.max(frame_h) as u32 / 6).max(3);
    let (mut count, mut lo, mut hi) = (0usize, f32::INFINITY, f32::NEG_INFINITY);
    for (index, c) in labels.components.iter().enumerate() {
        if c.area < 3
            || !(2..=max_height).contains(&c.height())
            || c.width() > max_width
            || !printed(index)
        {
            continue;
        }
        let (left, top) = ((sx0 as u32 + c.min_x) as f32, (sy0 as u32 + c.min_y) as f32);
        let (right, bottom) = (
            (sx0 as u32 + c.max_x + 1) as f32,
            (sy0 as u32 + c.max_y + 1) as f32,
        );
        let touching = match side {
            0 => left <= mx,
            1 => top <= my,
            2 => right >= frame_w as f32 - mx,
            _ => bottom >= frame_h as f32 - my,
        };
        let center = (f32::midpoint(left, right), f32::midpoint(top, bottom));
        if touching && inside(corners, center) {
            let along = if side.is_multiple_of(2) {
                center.1
            } else {
                center.0
            };
            count += 1;
            lo = lo.min(along);
            hi = hi.max(along);
        }
    }
    (count, lo, hi)
}

/// Whether a point lies inside a convex quad (either winding).
fn inside(corners: &Corners, (px, py): (f32, f32)) -> bool {
    let mut winding: Option<bool> = None;
    for k in 0..4 {
        let (ax, ay) = corners[k];
        let (bx, by) = corners[(k + 1) % 4];
        let cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        if cross.abs() < f32::EPSILON {
            continue;
        }
        let positive = cross > 0.0;
        if *winding.get_or_insert(positive) != positive {
            return false;
        }
    }
    true
}
