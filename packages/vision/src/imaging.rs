//! Pixel-level building blocks: rotation, area downscaling, integral images, binary
//! morphology, connected components, Otsu thresholding and perspective warping.

// Pixel math: coordinates are bounded by image dimensions (far below 2^24) and pixel values by
// 255, so the int/float and usize/i64 conversions here cannot lose meaningful precision or
// wrap, and checked conversions in the per-pixel loops would cost frame time. `mul_add` compiles to a slow libm
// call on targets built without FMA, so plain arithmetic is used deliberately.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops
)]

use bocr_vision_models::{GrayImage, Rotation};

/// Rotates an image clockwise by `rotation` (e.g. to make a camera frame upright).
#[must_use]
pub fn rotate(image: &GrayImage, rotation: Rotation) -> GrayImage {
    let (w, h) = (image.width as usize, image.height as usize);
    let src = &image.data;
    match rotation {
        Rotation::None => image.clone(),
        Rotation::Cw180 => {
            let mut data = src.clone();
            data.reverse();
            GrayImage::new(image.width, image.height, data)
        }
        Rotation::Cw90 => {
            let mut data = vec![0; w * h];
            for (y, row) in src.chunks_exact(w.max(1)).enumerate() {
                let out_x = h - 1 - y;
                for (x, &value) in row.iter().enumerate() {
                    data[x * h + out_x] = value;
                }
            }
            GrayImage::new(image.height, image.width, data)
        }
        Rotation::Cw270 => {
            let mut data = vec![0; w * h];
            for (y, row) in src.chunks_exact(w.max(1)).enumerate() {
                for (x, &value) in row.iter().enumerate() {
                    data[(w - 1 - x) * h + y] = value;
                }
            }
            GrayImage::new(image.height, image.width, data)
        }
    }
}

/// Area-average downscale to at most `max_width` pixels wide, keeping the aspect ratio.
///
/// Returns a copy when the image is already narrow enough (or `max_width` is 0).
#[must_use]
pub fn downscale(image: &GrayImage, max_width: u32) -> GrayImage {
    if max_width == 0 || image.width <= max_width || image.height == 0 {
        return image.clone();
    }
    let height = (u64::from(image.height) * u64::from(max_width) + u64::from(image.width) / 2)
        / u64::from(image.width);
    resize_area(image, max_width, (height as u32).max(1))
}

/// Resizes by averaging the source pixels covered by each output pixel.
///
/// Intended for downscaling; upscaling degenerates to nearest neighbour.
pub fn resize_area(image: &GrayImage, out_width: u32, out_height: u32) -> GrayImage {
    let (w, h) = (image.width as usize, image.height as usize);
    let (ow, oh) = (out_width.max(1) as usize, out_height.max(1) as usize);
    if w == 0 || h == 0 {
        return GrayImage::filled(ow as u32, oh as u32, 0);
    }
    let x_spans = spans(w, ow);
    let y_spans = spans(h, oh);
    let mut acc = vec![0u32; ow];
    let mut out = Vec::with_capacity(ow * oh);
    for &(y0, y1) in &y_spans {
        acc.fill(0);
        for row in image.data[y0 * w..y1 * w].chunks_exact(w) {
            for (sum, &(x0, x1)) in acc.iter_mut().zip(&x_spans) {
                *sum += row[x0..x1].iter().map(|&v| u32::from(v)).sum::<u32>();
            }
        }
        let rows = (y1 - y0) as u32;
        for (&sum, &(x0, x1)) in acc.iter().zip(&x_spans) {
            let count = rows * (x1 - x0) as u32;
            out.push(((sum + count / 2) / count) as u8);
        }
    }
    GrayImage::new(ow as u32, oh as u32, out)
}

/// Source index ranges `[start, end)` covered by each of `out` output cells.
fn spans(len: usize, out: usize) -> Vec<(usize, usize)> {
    (0..out)
        .map(|i| {
            let start = (i * len / out).min(len - 1);
            let end = ((i + 1) * len / out).clamp(start + 1, len);
            (start, end)
        })
        .collect()
}

/// Summed-area table with wrapping `u32` sums (box sums are exact as long as a single box
/// sums to less than 2^32, i.e. boxes under ~16.8 M pixels).
pub struct Integral {
    stride: usize,
    sums: Vec<u32>,
}

impl Integral {
    pub fn new(data: &[u8], w: usize, h: usize) -> Self {
        let stride = w + 1;
        let mut sums = vec![0u32; stride * (h + 1)];
        for y in 0..h {
            let mut row_sum = 0u32;
            let (above, below) = sums.split_at_mut((y + 1) * stride);
            let above = &above[y * stride..];
            for x in 0..w {
                row_sum = row_sum.wrapping_add(u32::from(data[y * w + x]));
                below[x + 1] = above[x + 1].wrapping_add(row_sum);
            }
        }
        Self { stride, sums }
    }

    /// Sum over `[x0, x1) x [y0, y1)`.
    pub fn sum(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> u32 {
        let s = &self.sums;
        let st = self.stride;
        s[y1 * st + x1]
            .wrapping_sub(s[y0 * st + x1])
            .wrapping_sub(s[y1 * st + x0])
            .wrapping_add(s[y0 * st + x0])
    }
}

/// Binary dilation of a 0/1 mask with a `(2r+1)^2` square.
pub fn dilate(mask: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    box_morph(mask, w, h, r, false)
}

/// Binary erosion of a 0/1 mask with a `(2r+1)^2` square; pixels outside the image are
/// ignored (so shapes touching the border are not eaten from the border).
pub fn erode(mask: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    box_morph(mask, w, h, r, true)
}

fn box_morph(mask: &[u8], w: usize, h: usize, r: usize, all: bool) -> Vec<u8> {
    let integral = Integral::new(mask, w, h);
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
        let row = &mut out[y * w..(y + 1) * w];
        for (x, value) in row.iter_mut().enumerate() {
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
            let sum = integral.sum(x0, y0, x1, y1);
            *value = u8::from(if all {
                sum as usize == (x1 - x0) * (y1 - y0)
            } else {
                sum > 0
            });
        }
    }
    out
}

/// Bounding box and size of one connected component (inclusive bounds).
#[derive(Clone, Copy, Debug)]
pub struct Component {
    pub area: u32,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
}

impl Component {
    const EMPTY: Self = Self {
        area: 0,
        min_x: u32::MAX,
        min_y: u32::MAX,
        max_x: 0,
        max_y: 0,
    };

    pub const fn width(&self) -> u32 {
        self.max_x + 1 - self.min_x
    }

    pub const fn height(&self) -> u32 {
        self.max_y + 1 - self.min_y
    }

    pub const fn touches_border(&self, w: usize, h: usize) -> bool {
        self.min_x == 0
            || self.min_y == 0
            || self.max_x as usize + 1 >= w
            || self.max_y as usize + 1 >= h
    }
}

/// Connected components of a mask: `labels[i] == 0` is background, `k` is `components[k - 1]`.
pub struct Labels {
    pub labels: Vec<u32>,
    pub components: Vec<Component>,
}

const fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let grand = parent[parent[x as usize] as usize];
        parent[x as usize] = grand;
        x = grand;
    }
    x
}

/// Two-pass union-find labeling of non-zero mask pixels (4- or 8-connected).
pub fn label_components(mask: &[u8], w: usize, h: usize, eight: bool) -> Labels {
    let mut labels = vec![0u32; w * h];
    let mut parent: Vec<u32> = vec![0];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] == 0 {
                continue;
            }
            let mut neighbours = [0u32; 4];
            let mut count = 0;
            let mut push = |index: usize| {
                if mask[index] != 0 {
                    neighbours[count] = labels[index];
                    count += 1;
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if y > 0 {
                push(i - w);
                if eight {
                    if x > 0 {
                        push(i - w - 1);
                    }
                    if x + 1 < w {
                        push(i - w + 1);
                    }
                }
            }
            if count == 0 {
                let label = parent.len() as u32;
                parent.push(label);
                labels[i] = label;
                continue;
            }
            let mut root = find(&mut parent, neighbours[0]);
            for &other in &neighbours[1..count] {
                let other = find(&mut parent, other);
                if other != root {
                    let (low, high) = (root.min(other), root.max(other));
                    parent[high as usize] = low;
                    root = low;
                }
            }
            labels[i] = root;
        }
    }
    // Roots are always the smallest label of their set, so a single increasing pass assigns
    // compact ids.
    let mut compact = vec![0u32; parent.len()];
    let mut components = Vec::new();
    for label in 1..parent.len() {
        let root = find(&mut parent, label as u32) as usize;
        if root == label {
            components.push(Component::EMPTY);
            compact[label] = components.len() as u32;
        } else {
            compact[label] = compact[root];
        }
    }
    for y in 0..h {
        for x in 0..w {
            let label = &mut labels[y * w + x];
            if *label == 0 {
                continue;
            }
            *label = compact[*label as usize];
            let c = &mut components[*label as usize - 1];
            c.area += 1;
            c.min_x = c.min_x.min(x as u32);
            c.max_x = c.max_x.max(x as u32);
            c.min_y = c.min_y.min(y as u32);
            c.max_y = c.max_y.max(y as u32);
        }
    }
    Labels { labels, components }
}

/// Luminance histogram.
pub fn histogram(data: &[u8]) -> [u32; 256] {
    let mut hist = [0u32; 256];
    for &value in data {
        hist[value as usize] += 1;
    }
    hist
}

/// Otsu's threshold: pixels `> threshold` are the bright class.
pub fn otsu(hist: &[u32; 256]) -> u8 {
    let total: f64 = hist.iter().map(|&c| f64::from(c)).sum();
    if total <= 0.0 {
        return 127;
    }
    let weighted: f64 = hist
        .iter()
        .enumerate()
        .map(|(value, &count)| value as f64 * f64::from(count))
        .sum();
    let (mut background, mut background_sum) = (0.0, 0.0);
    let (mut best, mut best_threshold) = (-1.0, 127u8);
    for (value, &count) in hist.iter().enumerate() {
        background += f64::from(count);
        background_sum += value as f64 * f64::from(count);
        let foreground = total - background;
        if background <= 0.0 || foreground <= 0.0 {
            continue;
        }
        let mean_b = background_sum / background;
        let mean_f = (weighted - background_sum) / foreground;
        let between = background * foreground * (mean_b - mean_f) * (mean_b - mean_f);
        if between > best {
            best = between;
            best_threshold = value as u8;
        }
    }
    best_threshold
}

/// Value below which `fraction` of the histogram mass lies.
pub fn percentile(hist: &[u32; 256], fraction: f32) -> u8 {
    let total: u64 = hist.iter().map(|&c| u64::from(c)).sum();
    let target = (total as f64 * f64::from(fraction)) as u64;
    let mut seen = 0u64;
    for (value, &count) in hist.iter().enumerate() {
        seen += u64::from(count);
        if seen > target {
            return value as u8;
        }
    }
    255
}

/// Projective map from the unit square `(0,0),(1,0),(1,1),(0,1)` to a quadrilateral.
#[derive(Clone, Copy, Debug)]
pub struct Homography {
    m: [f64; 8],
}

impl Homography {
    /// Square-to-quad map (Heckbert); `None` for degenerate quads.
    pub fn square_to_quad(corners: &[(f32, f32); 4]) -> Option<Self> {
        let p = corners.map(|(x, y)| (f64::from(x), f64::from(y)));
        let [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] = p;
        let sx = x0 - x1 + x2 - x3;
        let sy = y0 - y1 + y2 - y3;
        if sx.abs() < 1e-9 && sy.abs() < 1e-9 {
            return Some(Self {
                m: [x1 - x0, x3 - x0, x0, y1 - y0, y3 - y0, y0, 0.0, 0.0],
            });
        }
        let (dx1, dx2, dy1, dy2) = (x1 - x2, x3 - x2, y1 - y2, y3 - y2);
        let den = dx1 * dy2 - dx2 * dy1;
        if den.abs() < 1e-12 {
            return None;
        }
        let g = (sx * dy2 - dx2 * sy) / den;
        let k = (dx1 * sy - sx * dy1) / den;
        Some(Self {
            m: [
                x1 - x0 + g * x1,
                x3 - x0 + k * x3,
                x0,
                y1 - y0 + g * y1,
                y3 - y0 + k * y3,
                y0,
                g,
                k,
            ],
        })
    }

    /// Maps unit-square coordinates to quad coordinates.
    pub fn map(&self, u: f32, v: f32) -> (f32, f32) {
        let m = &self.m;
        let (u, v) = (f64::from(u), f64::from(v));
        let z = m[6] * u + m[7] * v + 1.0;
        (
            ((m[0] * u + m[1] * v + m[2]) / z) as f32,
            ((m[3] * u + m[4] * v + m[5]) / z) as f32,
        )
    }
}

/// Average top/bottom and left/right edge lengths of a quad (TL, TR, BR, BL).
pub fn quad_size(c: &[(f32, f32); 4]) -> (f32, f32) {
    let d = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1);
    (
        f32::midpoint(d(c[0], c[1]), d(c[3], c[2])),
        f32::midpoint(d(c[0], c[3]), d(c[1], c[2])),
    )
}

/// Perspective-rectifies the quad `corners` (pixel coordinates of `src`, TL, TR, BR, BL) into
/// an `out_w x out_h` image with bilinear sampling (edge pixels are replicated).
pub fn warp_quad(
    src: &GrayImage,
    corners: &[(f32, f32); 4],
    out_w: usize,
    out_h: usize,
) -> GrayImage {
    let (out_w, out_h) = (out_w.max(1), out_h.max(1));
    let Some(map) = Homography::square_to_quad(corners) else {
        return GrayImage::filled(out_w as u32, out_h as u32, 0);
    };
    let (sw, sh) = (src.width as usize, src.height as usize);
    if sw == 0 || sh == 0 {
        return GrayImage::filled(out_w as u32, out_h as u32, 0);
    }
    let coef = map.m;
    let (max_x, max_y) = ((sw - 1) as f64, (sh - 1) as f64);
    // Source position of output pixel (column i, row centre v), clamped, in 1/256 px.
    let position = |i: usize, bx: f64, by: f64, bz: f64| {
        let u = (i as f64 + 0.5) / out_w as f64;
        let z = coef[6] * u + bz;
        let x = ((coef[0] * u + bx) / z - 0.5).clamp(0.0, max_x);
        let y = ((coef[3] * u + by) / z - 0.5).clamp(0.0, max_y);
        ((x * 256.0) as i64, (y * 256.0) as i64)
    };
    // The projective map is evaluated exactly every WARP_KNOT pixels and interpolated linearly
    // in between (error far below a pixel; the division per pixel dominated the time).
    let mut out = Vec::with_capacity(out_w * out_h);
    for j in 0..out_h {
        let row_v = (j as f64 + 0.5) / out_h as f64;
        let (bx, by, bz) = (
            coef[1] * row_v + coef[2],
            coef[4] * row_v + coef[5],
            coef[7] * row_v + 1.0,
        );
        let mut start = 0;
        let mut from = position(0, bx, by, bz);
        while start < out_w {
            let end = (start + WARP_KNOT).min(out_w - 1);
            let to = position(end, bx, by, bz);
            let span = (end - start).max(1) as i64;
            let count = if end == out_w - 1 {
                end - start + 1
            } else {
                end - start
            };
            for k in 0..count as i64 {
                let x = from.0 + (to.0 - from.0) * k / span;
                let y = from.1 + (to.1 - from.1) * k / span;
                out.push(bilinear_fixed(&src.data, sw, sh, x, y));
            }
            start += count;
            from = to;
        }
    }
    GrayImage::new(out_w as u32, out_h as u32, out)
}

/// Output pixels between exact evaluations of the projective map in [`warp_quad`].
const WARP_KNOT: usize = 16;

/// Bilinear sample at `(x, y)` given in 1/256 pixel (non-negative, inside the image).
fn bilinear_fixed(data: &[u8], w: usize, h: usize, x: i64, y: i64) -> u8 {
    let (x0, y0) = ((x >> 8) as usize, (y >> 8) as usize);
    let (fx, fy) = ((x & 255) as u32, (y & 255) as u32);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (r0, r1) = (y0 * w, y1 * w);
    let top = u32::from(data[r0 + x0]) * (256 - fx) + u32::from(data[r0 + x1]) * fx;
    let bottom = u32::from(data[r1 + x0]) * (256 - fx) + u32::from(data[r1 + x1]) * fx;
    ((top * (256 - fy) + bottom * fy + 32768) >> 16) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotations_compose_to_identity() {
        let image = GrayImage::new(3, 2, vec![1, 2, 3, 4, 5, 6]);
        let cw = rotate(&image, Rotation::Cw90);
        assert_eq!((cw.width, cw.height), (2, 3));
        assert_eq!(cw.data, vec![4, 1, 5, 2, 6, 3]);
        assert_eq!(rotate(&cw, Rotation::Cw270), image);
        assert_eq!(
            rotate(&rotate(&image, Rotation::Cw180), Rotation::Cw180),
            image
        );
    }

    #[test]
    fn downscale_averages_blocks() {
        let image = GrayImage::new(4, 2, vec![0, 100, 200, 200, 0, 100, 200, 200]);
        let small = downscale(&image, 2);
        assert_eq!((small.width, small.height), (2, 1));
        assert_eq!(small.data, vec![50, 200]);
        assert_eq!(downscale(&image, 10), image);
    }

    #[test]
    fn labeling_separates_and_merges() {
        #[rustfmt::skip]
        let mask = [
            1, 1, 0, 1,
            0, 1, 0, 1,
            1, 0, 0, 1,
        ];
        let four = label_components(&mask, 4, 3, false);
        assert_eq!(four.components.len(), 3);
        let eight = label_components(&mask, 4, 3, true);
        assert_eq!(eight.components.len(), 2);
        assert_eq!(eight.components[0].area, 4);
    }

    #[test]
    fn homography_maps_corners() {
        let quad = [(10.0, 5.0), (90.0, 12.0), (80.0, 70.0), (15.0, 60.0)];
        let map = Homography::square_to_quad(&quad).expect("homography");
        for (corner, (u, v)) in quad
            .iter()
            .zip([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        {
            let (x, y) = map.map(u, v);
            assert!((x - corner.0).abs() < 1e-3 && (y - corner.1).abs() < 1e-3);
        }
    }

    #[test]
    fn otsu_splits_bimodal() {
        let mut data = vec![40u8; 100];
        data.extend(vec![200u8; 100]);
        let t = otsu(&histogram(&data));
        assert!((40..200).contains(&t));
    }
}
