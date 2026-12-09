//! Phone-photo simulation of a synthetic book page: perspective, page curl, uneven light,
//! glare, defocus, motion blur, sensor noise, JPEG and partial framing.

use bocr_ocr::testing::{Canvas, SyntheticPage};
use bocr_vision::models::{GrayImage, Point, Quad};

/// `DejaVu` Serif x-height as a fraction of the em.
pub const X_HEIGHT_EM: f32 = 0.519;

/// Deterministic splitmix64 generator.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x2545_f491_4f6c_dd1d)
    }

    pub const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// Standard normal sample (Box-Muller).
    pub fn gauss(&mut self) -> f32 {
        let a = self.unit().max(1e-7);
        let b = self.unit();
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
}

/// Visible part of the page as fractions of its width/height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crop {
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
}

impl Crop {
    pub const FULL: Self = Self {
        u0: 0.0,
        v0: 0.0,
        u1: 1.0,
        v1: 1.0,
    };
}

/// A finger (or thumb) lying on the page: a capsule from `from` to `to` (page fractions)
/// with `radius` in inches, rendered as soft-shaded skin of brightness `tone` (0-255).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finger {
    pub from: (f32, f32),
    pub to: (f32, f32),
    pub radius: f32,
    pub tone: f32,
}

impl Finger {
    /// Bounding box in page fractions (left, top, right, bottom), clipped to the page.
    pub fn bounds(&self, width_in: f32, height_in: f32) -> (f32, f32, f32, f32) {
        let (ru, rv) = (self.radius / width_in, self.radius / height_in);
        (
            (self.from.0.min(self.to.0) - ru).max(0.0),
            (self.from.1.min(self.to.1) - rv).max(0.0),
            (self.from.0.max(self.to.0) + ru).min(1.0),
            (self.from.1.max(self.to.1) + rv).min(1.0),
        )
    }

    /// Distance (inches) of page point `(u, v)` from the finger's axis.
    pub fn distance(&self, u: f32, v: f32, width_in: f32, height_in: f32) -> f32 {
        let (ax, ay) = (self.from.0 * width_in, self.from.1 * height_in);
        let (bx, by) = (self.to.0 * width_in, self.to.1 * height_in);
        let (px, py) = (u * width_in, v * height_in);
        let (dx, dy) = (bx - ax, by - ay);
        let t = (((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy).max(1e-6)).clamp(0.0, 1.0);
        ((px - ax - t * dx).powi(2) + (py - ay - t * dy).powi(2)).sqrt()
    }
}

/// How a photo is degraded. Lengths are in photo pixels unless stated.
#[derive(Clone, Debug)]
pub struct Degradation {
    pub name: &'static str,
    /// Body x-height in the photo.
    pub x_height: f32,
    /// Keystone/perspective strength (corner displacement, fraction of page width).
    pub tilt: f32,
    /// In-plane rotation in degrees.
    pub rotate: f32,
    /// Page curl strength (fraction of page height).
    pub curl: f32,
    /// Illumination falloff 0-1 (gradient plus gutter shadow).
    pub light: f32,
    /// Gaussian defocus sigma.
    pub blur: f32,
    /// Horizontal motion blur length.
    pub motion: f32,
    /// Sensor noise sigma (0-255).
    pub noise: f32,
    /// JPEG quality, if compressed.
    pub jpeg: Option<u8>,
    /// Visible part of the page.
    pub crop: Crop,
    /// Glare blob strength 0-1.
    pub glare: f32,
    /// Page-outline detection error (fraction of page width per corner).
    pub quad_jitter: f32,
    /// Vertical error of the detected outline's top-right and bottom-right corners
    /// (fractions of the page height, positive down): rectification then leaves rows whose
    /// slope changes down the page (keystone).
    pub quad_skew: (f32, f32),
    /// Fingers resting on the page.
    pub fingers: Vec<Finger>,
    /// Width of a strip of the neighbouring page left of this one that the page outline
    /// wrongly includes (fraction of the page width; 0: none).
    pub neighbour: f32,
}

impl Degradation {
    /// A clean, well-framed photo with the given x-height.
    pub const fn clean(name: &'static str, x_height: f32) -> Self {
        Self {
            name,
            x_height,
            tilt: 0.0,
            rotate: 0.0,
            curl: 0.0,
            light: 0.0,
            blur: 0.0,
            motion: 0.0,
            noise: 0.0,
            jpeg: None,
            crop: Crop::FULL,
            glare: 0.0,
            quad_jitter: 0.0,
            quad_skew: (0.0, 0.0),
            fingers: Vec::new(),
            neighbour: 0.0,
        }
    }

    /// A typical handheld phone photo: mild everything.
    pub const fn phone(name: &'static str, x_height: f32) -> Self {
        Self {
            name,
            x_height,
            tilt: 0.04,
            rotate: 1.5,
            curl: 0.012,
            light: 0.35,
            blur: 0.7,
            motion: 0.0,
            noise: 4.0,
            jpeg: Some(88),
            crop: Crop::FULL,
            glare: 0.0,
            quad_jitter: 0.004,
            quad_skew: (0.0, 0.0),
            fingers: Vec::new(),
            neighbour: 0.0,
        }
    }
}

/// One word of the ground truth: text and box in page fractions.
#[derive(Clone, Debug)]
pub struct TruthWord {
    pub text: String,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

/// The rendered page's body lines with word boxes (page fractions).
pub fn truth_lines(page: &SyntheticPage) -> Vec<Vec<TruthWord>> {
    let canvas = Canvas::new(1, 1);
    let ppi = page.ppi as f32;
    let (page_w, page_h) = (page.width_in * ppi, page.height_in * ppi);
    let body_px = page.body_pt / 72.0 * ppi;
    let left = page.side_margin_in * ppi;
    let mut baseline = page.body_top_in * ppi;
    let mut out = Vec::new();
    if let Some(heading) = &page.chapter_heading {
        let heading_px = body_px * 1.6;
        let w = canvas.text_width(heading, heading_px);
        let x = (page_w - w) / 2.0;
        out.push(words_of(
            &canvas, heading, x, baseline, heading_px, page_w, page_h,
        ));
        baseline += body_px * page.leading * 3.0;
    }
    let pitch = body_px * page.leading;
    let bottom = page_h - page.body_bottom_in * ppi;
    for (index, (indented, line)) in page.wrapped_lines().into_iter().enumerate() {
        if baseline > bottom || page.max_lines.is_some_and(|max| index >= max) {
            break;
        }
        let x = if indented { left + body_px * 1.5 } else { left };
        out.push(words_of(
            &canvas, &line, x, baseline, body_px, page_w, page_h,
        ));
        baseline += pitch;
    }
    out
}

fn words_of(
    canvas: &Canvas,
    line: &str,
    x: f32,
    baseline: f32,
    px: f32,
    page_w: f32,
    page_h: f32,
) -> Vec<TruthWord> {
    let mut out = Vec::new();
    let mut prefix = String::new();
    for word in line.split(' ') {
        if !prefix.is_empty() {
            prefix.push(' ');
        }
        let start = x + canvas.text_width(&prefix, px);
        prefix.push_str(word);
        let end = x + canvas.text_width(&prefix, px);
        out.push(TruthWord {
            text: word.to_string(),
            left: start / page_w,
            right: end / page_w,
            top: (baseline - 0.76 * px) / page_h,
            bottom: (baseline + 0.24 * px) / page_h,
        });
    }
    out
}

/// Body text that may legitimately be read near the top/bottom crop edges: fully visible
/// words on lines whose x-height band is at least half visible.
pub fn loose_truth(lines: &[Vec<TruthWord>], crop: Crop) -> Vec<String> {
    lines
        .iter()
        .map(|words| {
            words
                .iter()
                .filter(|w| {
                    let baseline = w.bottom - (w.bottom - w.top) * 0.24;
                    let x_top = baseline - (w.bottom - w.top) * X_HEIGHT_EM;
                    let middle_y = (baseline + x_top) / 2.0;
                    w.left >= crop.u0
                        && w.right <= crop.u1
                        && middle_y >= crop.v0
                        && middle_y <= crop.v1
                })
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|line| !line.is_empty())
        .collect()
}

/// Body text visible in `crop`: words fully inside it, per line (empty lines dropped).
pub fn visible_truth(lines: &[Vec<TruthWord>], crop: Crop) -> Vec<String> {
    lines
        .iter()
        .map(|words| {
            words
                .iter()
                .filter(|w| {
                    // Readable when the whole width and the x-height band are visible.
                    let x_top = w.bottom - (w.bottom - w.top) * (0.24 + X_HEIGHT_EM);
                    let baseline = w.bottom - (w.bottom - w.top) * 0.24;
                    w.left >= crop.u0
                        && w.right <= crop.u1
                        && x_top >= crop.v0
                        && baseline <= crop.v1
                })
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|line| !line.is_empty())
        .collect()
}

/// A simulated photo and the page outline the detector would report.
pub struct Photo {
    pub image: GrayImage,
    pub quad: Quad,
    /// The page as rendered (ground truth geometry comes from it).
    pub rendered: SyntheticPage,
}

/// 3x3 homography (row-major, `m[8] = 1`).
#[derive(Clone, Copy)]
struct Homography([f64; 9]);

impl Homography {
    /// Maps the four `from` points onto the four `to` points.
    fn from_points(from: [(f64, f64); 4], to: [(f64, f64); 4]) -> Self {
        let mut a = [[0.0_f64; 9]; 8];
        for k in 0..4 {
            let ((x, y), (u, v)) = (from[k], to[k]);
            a[2 * k] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
            a[2 * k + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
        }
        // Gaussian elimination with partial pivoting.
        for col in 0..8 {
            let pivot = (col..8)
                .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
                .unwrap();
            a.swap(col, pivot);
            for row in 0..8 {
                if row != col {
                    let f = a[row][col] / a[col][col];
                    for c in col..9 {
                        a[row][c] -= f * a[col][c];
                    }
                }
            }
        }
        let mut m = [0.0; 9];
        for (i, row) in a.iter().enumerate() {
            m[i] = row[8] / row[i];
        }
        m[8] = 1.0;
        Self(m)
    }

    fn map(&self, x: f64, y: f64) -> (f64, f64) {
        let m = &self.0;
        let z = m[6] * x + m[7] * y + m[8];
        (
            (m[0] * x + m[1] * y + m[2]) / z,
            (m[3] * x + m[4] * y + m[5]) / z,
        )
    }
}

fn bilinear(image: &GrayImage, x: f32, y: f32) -> f32 {
    let (w, h) = (image.width as usize, image.height as usize);
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let p = |xx: usize, yy: usize| f32::from(image.data[yy * w + xx]);
    let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
    let bottom = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// Separable Gaussian blur of a float image.
fn gaussian(img: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.05 {
        return;
    }
    let radius = (sigma * 3.0).ceil() as isize;
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f32 = kernel.iter().sum();
    let kernel: Vec<f32> = kernel.iter().map(|k| k / sum).collect();
    convolve(img, w, h, &kernel, true);
    convolve(img, w, h, &kernel, false);
}

fn convolve(img: &mut [f32], w: usize, h: usize, kernel: &[f32], horizontal: bool) {
    let radius = (kernel.len() / 2) as isize;
    let src = img.to_vec();
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (k, weight) in kernel.iter().enumerate() {
                let d = k as isize - radius;
                let (sx, sy) = if horizontal {
                    ((x as isize + d).clamp(0, w as isize - 1) as usize, y)
                } else {
                    (x, (y as isize + d).clamp(0, h as isize - 1) as usize)
                };
                acc += weight * src[sy * w + sx];
            }
            img[y * w + x] = acc;
        }
    }
}

/// `value` with any finger covering page point `(u, v)` drawn over it: a rounded,
/// side-lit cylinder of skin with a soft edge and a faint texture.
#[allow(clippy::too_many_arguments)]
fn skin(
    fingers: &[Finger],
    value: f32,
    u: f32,
    v: f32,
    width_in: f32,
    height_in: f32,
    x: usize,
    y: usize,
) -> f32 {
    let mut value = value;
    for finger in fingers {
        let d = finger.distance(u, v, width_in, height_in) / finger.radius;
        if d >= 1.0 {
            continue;
        }
        let round = (1.0 - d * d).max(0.0).sqrt();
        let texture = 4.0 * (((x * 13 + y * 7) % 11) as f32 / 10.0 - 0.5);
        let shaded = finger.tone * (0.62 + 0.38 * round) + texture;
        // Soft edge over the outer 15% of the radius; a faint shadow just outside it.
        let alpha = ((1.0 - d) / 0.15).clamp(0.0, 1.0);
        value = value * (1.0 - alpha) + shaded * alpha;
    }
    value
}

/// The page with a strip (`fraction` of its width) of a neighbouring page on its left,
/// separated by a darker gutter.
fn with_neighbour_strip(page: &SyntheticPage, render: &GrayImage, fraction: f32) -> GrayImage {
    let mut neighbour = page.clone();
    // Different text on the neighbouring page: the body starts elsewhere.
    let shift = neighbour.paragraphs.len() / 2;
    neighbour.paragraphs.rotate_left(shift);
    let other = neighbour.render();
    let (w, h) = (render.width as usize, render.height as usize);
    let strip = (w as f32 * fraction).round() as usize;
    let total = w + strip;
    let mut data = vec![255_u8; total * h];
    let gutter = (w as f32 * 0.03) as usize;
    for y in 0..h {
        for x in 0..total {
            let value = if x < strip {
                other.data[y * w + (w - strip + x)]
            } else {
                render.data[y * w + (x - strip)]
            };
            let distance = x.abs_diff(strip) as f32 / gutter.max(1) as f32;
            let shade = if distance < 1.0 {
                0.55 + 0.45 * distance
            } else {
                1.0
            };
            data[y * total + x] = (f32::from(value) * shade).round() as u8;
        }
    }
    GrayImage::new(total as u32, h as u32, data)
}

/// Whether a truth word comes within `pad_in` inches of any finger's actual shape.
fn under_finger(
    w: &TruthWord,
    fingers: &[Finger],
    width_in: f32,
    height_in: f32,
    pad_in: f32,
) -> bool {
    (0..=8).any(|i| {
        (0..=2).any(|j| {
            let u = w.left + (w.right - w.left) * i as f32 / 8.0;
            let v = w.top + (w.bottom - w.top) * j as f32 / 2.0;
            fingers
                .iter()
                .any(|f| f.distance(u, v, width_in, height_in) < f.radius + pad_in)
        })
    })
}

/// Body text not hidden by `fingers`: words whose box keeps `pad_in` inches clear of every
/// finger's actual shape, per line (empty lines dropped).
pub fn unhidden_truth(
    lines: &[Vec<TruthWord>],
    fingers: &[Finger],
    width_in: f32,
    height_in: f32,
    pad_in: f32,
) -> Vec<String> {
    lines
        .iter()
        .map(|words| {
            words
                .iter()
                .filter(|w| !under_finger(w, fingers, width_in, height_in, pad_in))
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|line| !line.is_empty())
        .collect()
}

/// The visible runs of words of each line (a finger splits a line into pieces).
pub fn unhidden_segments(
    lines: &[Vec<TruthWord>],
    fingers: &[Finger],
    width_in: f32,
    height_in: f32,
    pad_in: f32,
) -> Vec<String> {
    let mut out = Vec::new();
    for words in lines {
        let mut run: Vec<&str> = Vec::new();
        for w in words {
            if under_finger(w, fingers, width_in, height_in, pad_in) {
                if !run.is_empty() {
                    out.push(run.join(" "));
                    run.clear();
                }
            } else {
                run.push(w.text.as_str());
            }
        }
        if !run.is_empty() {
            out.push(run.join(" "));
        }
    }
    out
}

/// Renders `page` and photographs it with `degradation`.
pub fn photograph(page: &SyntheticPage, degradation: &Degradation, seed: u64) -> Photo {
    let mut rng = Rng::new(seed);
    let d = degradation;
    let photo_ppi = d.x_height / (X_HEIGHT_EM * page.body_pt / 72.0);
    let render_ppi = (photo_ppi * 1.6).clamp(200.0, 640.0).round() as u32;
    let rendered = SyntheticPage {
        ppi: render_ppi,
        ..page.clone()
    };
    let mut render = rendered.render();
    let widen = 1.0 + d.neighbour;
    if d.neighbour > 0.0 {
        render = with_neighbour_strip(&rendered, &render, d.neighbour);
    }
    let (page_w, page_h) = (
        f64::from(page.width_in * widen * photo_ppi),
        f64::from(page.height_in * photo_ppi),
    );

    // Page corners in a large "world" photo: keystone + rotation + jitter.
    let tilt = f64::from(d.tilt) * page_w;
    let angle = f64::from(d.rotate).to_radians();
    let (cx, cy) = (page_w / 2.0, page_h / 2.0);
    let corners_flat = [(0.0, 0.0), (page_w, 0.0), (page_w, page_h), (0.0, page_h)];
    let mut corners = [(0.0, 0.0); 4];
    for (k, &(x, y)) in corners_flat.iter().enumerate() {
        // Keystone: the far (top) edge is narrower.
        let inward = if k < 2 { tilt } else { -tilt * 0.3 };
        let x = if x < cx { x + inward } else { x - inward };
        let jx = f64::from(rng.range(-1.0, 1.0)) * tilt * 0.3;
        let jy = f64::from(rng.range(-1.0, 1.0)) * tilt * 0.3;
        let (dx, dy) = (x + jx - cx, y + jy - cy);
        corners[k] = (
            cx + dx * angle.cos() - dy * angle.sin(),
            cy + dx * angle.sin() + dy * angle.cos(),
        );
    }
    let to_photo = Homography::from_points(corners_flat, corners);
    let to_flat = Homography::from_points(corners, corners_flat);

    // Photo frame: bounding box of the visible part, plus a background margin on uncut sides.
    let c = d.crop;
    let crop_flat = [
        (f64::from(c.u0) * page_w, f64::from(c.v0) * page_h),
        (f64::from(c.u1) * page_w, f64::from(c.v0) * page_h),
        (f64::from(c.u1) * page_w, f64::from(c.v1) * page_h),
        (f64::from(c.u0) * page_w, f64::from(c.v1) * page_h),
    ];
    let crop_photo: Vec<(f64, f64)> = crop_flat.iter().map(|&(x, y)| to_photo.map(x, y)).collect();
    let margin = 0.05 * page_w;
    let min_x = crop_photo.iter().map(|p| p.0).fold(f64::MAX, f64::min)
        - if c.u0 <= 0.0 { margin } else { 0.0 };
    let max_x = crop_photo.iter().map(|p| p.0).fold(f64::MIN, f64::max)
        + if c.u1 >= 1.0 { margin } else { 0.0 };
    let min_y = crop_photo.iter().map(|p| p.1).fold(f64::MAX, f64::min)
        - if c.v0 <= 0.0 { margin } else { 0.0 };
    let max_y = crop_photo.iter().map(|p| p.1).fold(f64::MIN, f64::max)
        + if c.v1 >= 1.0 { margin } else { 0.0 };
    let (w, h) = (
        (max_x - min_x).ceil() as usize,
        (max_y - min_y).ceil() as usize,
    );

    let glare_at = (rng.range(0.3, 0.7), rng.range(0.3, 0.7));
    let (rw, rh) = (render.width as f32, render.height as f32);
    let gutter = 0.18_f32;
    let mut img = vec![0.0_f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = to_flat.map(x as f64 + 0.5 + min_x, y as f64 + 0.5 + min_y);
            let (u, v) = ((fx / page_w) as f32, (fy / page_h) as f32);
            let value = if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                // Page curl: gutter (left edge) bends lines and compresses them; the whole
                // page bows a little.
                let s = if u < gutter {
                    ((gutter - u) / gutter).powi(2)
                } else {
                    0.0
                };
                let su = u + d.curl * s * gutter * 2.0;
                let sv = v + d.curl
                    * (s * (2.0 * v - 1.0) * 1.5 + (1.0 - (2.0 * u - 1.0).powi(2)) * 0.6);
                // 2x2 supersampling of the render.
                let step = rw / (page_w as f32) / 2.0;
                let mut p = 0.0;
                for (ox, oy) in [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)] {
                    p += bilinear(&render, su * rw + ox * step, sv * rh + oy * step);
                }
                let reflectance = 0.1 + 0.9 * (p / 4.0) / 255.0;
                let gradient = 1.0 - d.light * 0.45 * (x as f32 / w as f32);
                let shadow = 1.0 - d.light * 0.55 * (-u / 0.07).exp();
                let mut value = 215.0 * (gradient * shadow).max(0.15) * reflectance;
                if d.glare > 0.0 {
                    let (gx, gy) = ((u - glare_at.0) / 0.13, (v - glare_at.1) / 0.09);
                    let f = (-(gx * gx + gy * gy)).exp();
                    value += (300.0 - value) * d.glare * f;
                }
                value
            } else {
                45.0 + 10.0 * ((x / 7 + y / 11) % 3) as f32
            };
            let value = skin(&d.fingers, value, u, v, page.width_in, page.height_in, x, y);
            img[y * w + x] = value;
        }
    }
    gaussian(&mut img, w, h, d.blur);
    if d.motion >= 1.0 {
        let n = d.motion.round() as usize;
        let kernel = vec![1.0 / n as f32; n | 1];
        convolve(&mut img, w, h, &kernel, true);
    }
    let data: Vec<u8> = img
        .iter()
        .map(|v| (v + d.noise * rng.gauss()).round().clamp(0.0, 255.0) as u8)
        .collect();
    let mut image = GrayImage::new(w as u32, h as u32, data);
    if let Some(quality) = d.jpeg {
        let bytes = bocr_vision::encode_jpeg(&image, quality).expect("jpeg encode");
        image = bocr_vision::decode_image(&bytes).expect("jpeg decode");
    }

    // The detector's outline of the visible part, with a little error.
    let jitter = f64::from(d.quad_jitter) * page_w;
    let mut points = [Point { x: 0.0, y: 0.0 }; 4];
    for (k, &(px, py)) in crop_photo.iter().enumerate() {
        // Corners are top-left, top-right, bottom-right, bottom-left.
        let skew = match k {
            1 => f64::from(d.quad_skew.0) * page_h,
            2 => f64::from(d.quad_skew.1) * page_h,
            _ => 0.0,
        };
        let px = (px - min_x + f64::from(rng.range(-1.0, 1.0)) * jitter).clamp(0.0, w as f64);
        let py =
            (py - min_y + skew + f64::from(rng.range(-1.0, 1.0)) * jitter).clamp(0.0, h as f64);
        points[k] = Point {
            x: (px / w as f64) as f32,
            y: (py / h as f64) as f32,
        };
    }
    Photo {
        image,
        quad: Quad { corners: points },
        rendered,
    }
}
