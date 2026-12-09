//! Procedural book scenes for vision tests (no fixture files).

#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops,
    clippy::missing_panics_doc
)]

use bocr_vision::models::GrayImage;

/// Deterministic splitmix64 generator.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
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
}

/// One line of word blobs in page coordinates (`u`, `v` in 0..1).
struct TextLine {
    words: Vec<(f32, f32, bool)>,
}

/// Page text: lines of dark word rectangles with paragraph structure.
pub struct Layout {
    top: f32,
    pitch: f32,
    x_height: f32,
    lines: Vec<TextLine>,
}

impl Layout {
    /// `x_height` and `pitch` are fractions of the page height.
    pub fn new(seed: u64, x_height: f32, pitch: f32) -> Self {
        let mut rng = Rng::new(seed);
        let (left, right, top, bottom) = (0.1, 0.9, 0.08, 0.92);
        let count = ((bottom - top) / pitch) as usize;
        let mut lines = Vec::with_capacity(count);
        let mut remaining_in_paragraph = 0;
        for _ in 0..count {
            let mut words = Vec::new();
            if remaining_in_paragraph == 0 {
                remaining_in_paragraph = 2 + (rng.next_u64() % 9) as usize;
                if rng.unit() < 0.35 {
                    lines.push(TextLine { words });
                    continue;
                }
            }
            remaining_in_paragraph -= 1;
            let first = lines.last().is_none_or(|l: &TextLine| l.words.is_empty());
            let end = if remaining_in_paragraph == 0 {
                rng.range(left + 0.15, right - 0.05)
            } else {
                right
            };
            let mut u = if first { left + 0.05 } else { left };
            loop {
                let width = rng.range(0.025, 0.11);
                if u + width > end {
                    break;
                }
                words.push((u, u + width, rng.unit() < 0.5));
                u += width + rng.range(0.014, 0.022);
            }
            lines.push(TextLine { words });
        }
        Self {
            top,
            pitch,
            x_height,
            lines,
        }
    }

    /// Whether page point `(u, v)` is ink.
    pub fn ink(&self, u: f32, v: f32) -> bool {
        let ascender = self.x_height * 0.45;
        let rel = v - self.top + ascender;
        if rel < 0.0 {
            return false;
        }
        let index = (rel / self.pitch) as usize;
        let Some(line) = self.lines.get(index) else {
            return false;
        };
        let baseline_top = self.top + index as f32 * self.pitch;
        if v > baseline_top + self.x_height {
            return false;
        }
        line.words.iter().any(|&(a, b, tall)| {
            u >= a && u < b && (v >= baseline_top || (tall && v >= baseline_top - ascender))
        })
    }
}

/// What is printed on a page quad.
pub enum Content {
    Single(Layout),
    /// An empty page.
    Blank,
    /// Two pages side by side with gutter shading of the given depth (0..1).
    Spread(Layout, Layout, f32),
}

pub struct Page {
    /// Frame-pixel corners TL, TR, BR, BL.
    pub quad: [(f32, f32); 4],
    pub content: Content,
    pub paper: f32,
    /// Spine shading along the left (`u = 0`) or right (`u = 1`) edge:
    /// `(edge, depth 0..1, width as a fraction of the page width)`.
    pub gutter: Option<(f32, f32, f32)>,
}

/// A finger lying on the scene: a capsule from `from` (usually outside the frame) to the tip
/// `to`, with rounded shading and a darker contour.
#[derive(Clone, Copy)]
pub struct Finger {
    pub from: (f32, f32),
    pub to: (f32, f32),
    pub radius: f32,
    /// Skin tone along the finger's axis (lit skin can be close to the paper tone).
    pub tone: f32,
}

pub struct Scene {
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub pages: Vec<Page>,
    /// Saturated ellipse `(cx, cy, r)`.
    pub glare: Option<(f32, f32, f32)>,
    /// Dark ellipse `(cx, cy, rx, ry)`.
    pub occluder: Option<(f32, f32, f32, f32)>,
    pub fingers: Vec<Finger>,
    pub blur: usize,
    pub noise: i32,
    /// Global brightness multiplier.
    pub exposure: f32,
}

impl Scene {
    pub fn new(width: u32, height: u32, pages: Vec<Page>) -> Self {
        Self {
            width,
            height,
            seed: 7,
            pages,
            glare: None,
            occluder: None,
            fingers: Vec::new(),
            blur: 0,
            noise: 3,
            exposure: 1.0,
        }
    }

    pub fn render(&self) -> GrayImage {
        let (w, h) = (self.width as usize, self.height as usize);
        let mut img = vec![0f32; w * h];
        background(&mut img, w, h, self.seed);
        for page in &self.pages {
            draw_page(&mut img, w, h, page);
        }
        if let Some((cx, cy, rx, ry)) = self.occluder {
            for_ellipse(w, h, cx, cy, rx, ry, |i, _| img[i] = 100.0);
        }
        for finger in &self.fingers {
            draw_finger(&mut img, w, h, finger);
        }
        if let Some((cx, cy, r)) = self.glare {
            for_ellipse(w, h, cx, cy, r * 1.4, r * 1.4, |i, d| {
                img[i] = if d < 0.7 {
                    255.0
                } else {
                    img[i] + (255.0 - img[i]) * (1.0 - (d - 0.7) / 0.3)
                };
            });
        }
        if self.blur > 0 {
            box_blur(&mut img, w, h, self.blur);
        }
        let mut rng = Rng::new(self.seed ^ 0xABCD);
        let span = (2 * self.noise + 1) as u64;
        let data = img
            .iter()
            .map(|&v| {
                let n = if self.noise > 0 {
                    (rng.next_u64() % span) as i32 - self.noise
                } else {
                    0
                };
                ((v * self.exposure) as i32 + n).clamp(0, 255) as u8
            })
            .collect();
        GrayImage::new(self.width, self.height, data)
    }
}

fn background(img: &mut [f32], w: usize, h: usize, seed: u64) {
    let cell = 24;
    let (gw, gh) = (w / cell + 2, h / cell + 2);
    let mut rng = Rng::new(seed);
    let grid: Vec<f32> = (0..gw * gh).map(|_| rng.range(30.0, 95.0)).collect();
    for y in 0..h {
        for x in 0..w {
            let (gx, gy) = (x / cell, y / cell);
            let (fx, fy) = (
                (x % cell) as f32 / cell as f32,
                (y % cell) as f32 / cell as f32,
            );
            let g = |a: usize, b: usize| grid[b * gw + a];
            let top = g(gx, gy) * (1.0 - fx) + g(gx + 1, gy) * fx;
            let bottom = g(gx, gy + 1) * (1.0 - fx) + g(gx + 1, gy + 1) * fx;
            img[y * w + x] = top * (1.0 - fy) + bottom * fy;
        }
    }
}

/// Inverse of the unit-square-to-quad homography, as a 3x3 matrix.
fn inverse_homography(q: &[(f32, f32); 4]) -> [f64; 9] {
    let p = q.map(|(x, y)| (f64::from(x), f64::from(y)));
    let [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] = p;
    let (sx, sy) = (x0 - x1 + x2 - x3, y0 - y1 + y2 - y3);
    let (dx1, dx2, dy1, dy2) = (x1 - x2, x3 - x2, y1 - y2, y3 - y2);
    let den = dx1 * dy2 - dx2 * dy1;
    let g = (sx * dy2 - dx2 * sy) / den;
    let k = (dx1 * sy - sx * dy1) / den;
    let m = [
        x1 - x0 + g * x1,
        x3 - x0 + k * x3,
        x0,
        y1 - y0 + g * y1,
        y3 - y0 + k * y3,
        y0,
        g,
        k,
        1.0,
    ];
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    [
        (m[4] * m[8] - m[5] * m[7]) / det,
        (m[2] * m[7] - m[1] * m[8]) / det,
        (m[1] * m[5] - m[2] * m[4]) / det,
        (m[5] * m[6] - m[3] * m[8]) / det,
        (m[0] * m[8] - m[2] * m[6]) / det,
        (m[2] * m[3] - m[0] * m[5]) / det,
        (m[3] * m[7] - m[4] * m[6]) / det,
        (m[1] * m[6] - m[0] * m[7]) / det,
        (m[0] * m[4] - m[1] * m[3]) / det,
    ]
}

fn draw_page(img: &mut [f32], w: usize, h: usize, page: &Page) {
    let inv = inverse_homography(&page.quad);
    let xs = page.quad.map(|c| c.0);
    let ys = page.quad.map(|c| c.1);
    let x0 = xs.iter().copied().fold(f32::INFINITY, f32::min).max(0.0) as usize;
    let x1 = (xs.iter().copied().fold(0.0, f32::max).ceil() as usize).min(w);
    let y0 = ys.iter().copied().fold(f32::INFINITY, f32::min).max(0.0) as usize;
    let y1 = (ys.iter().copied().fold(0.0, f32::max).ceil() as usize).min(h);
    for y in y0..y1 {
        for x in x0..x1 {
            let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
            let z = inv[6] * fx + inv[7] * fy + inv[8];
            let u = ((inv[0] * fx + inv[1] * fy + inv[2]) / z) as f32;
            let v = ((inv[3] * fx + inv[4] * fy + inv[5]) / z) as f32;
            if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                continue;
            }
            img[y * w + x] = shade(page, u, v);
        }
    }
}

fn draw_finger(img: &mut [f32], w: usize, h: usize, finger: &Finger) {
    let (ax, ay) = finger.from;
    let (bx, by) = finger.to;
    let r = finger.radius;
    let x0 = (ax.min(bx) - r).max(0.0) as usize;
    let x1 = ((ax.max(bx) + r).ceil().max(0.0) as usize).min(w);
    let y0 = (ay.min(by) - r).max(0.0) as usize;
    let y1 = ((ay.max(by) + r).ceil().max(0.0) as usize).min(h);
    let (dx, dy) = (bx - ax, by - ay);
    let len2 = (dx * dx + dy * dy).max(1e-6);
    for y in y0..y1 {
        for x in x0..x1 {
            let (px, py) = (x as f32 + 0.5 - ax, y as f32 + 0.5 - ay);
            let t = ((px * dx + py * dy) / len2).clamp(0.0, 1.0);
            let d = (px - t * dx).hypot(py - t * dy) / r;
            if d >= 1.0 {
                continue;
            }
            // Rounded shading across the finger and a dark rim where it meets the page.
            let mut tone = finger.tone * (1.0 - 0.18 * d * d);
            if d > 0.88 {
                tone *= 0.8;
            }
            img[y * w + x] = tone;
        }
    }
}

fn shade(page: &Page, u: f32, v: f32) -> f32 {
    let ink = 35.0;
    let paper = page.gutter.map_or(page.paper, |(edge, depth, width)| {
        let d = (u - edge) / width;
        page.paper * (1.0 - depth * (-d * d).exp())
    });
    match &page.content {
        Content::Blank => paper,
        Content::Single(layout) => {
            if layout.ink(u, v) {
                ink
            } else {
                paper
            }
        }
        Content::Spread(left, right, depth) => {
            let d = (u - 0.5) / 0.035;
            let factor = 1.0 - depth * (-d * d).exp();
            let hit = if u < 0.5 {
                left.ink(u * 2.0, v)
            } else {
                right.ink((u - 0.5) * 2.0, v)
            };
            if hit { ink } else { page.paper * factor }
        }
    }
}

fn for_ellipse(
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    mut f: impl FnMut(usize, f32),
) {
    let y0 = (cy - ry).max(0.0) as usize;
    let y1 = ((cy + ry).ceil() as usize).min(h);
    let x0 = (cx - rx).max(0.0) as usize;
    let x1 = ((cx + rx).ceil() as usize).min(w);
    for y in y0..y1 {
        for x in x0..x1 {
            let (dx, dy) = ((x as f32 - cx) / rx, (y as f32 - cy) / ry);
            let d = (dx * dx + dy * dy).sqrt();
            if d < 1.0 {
                f(y * w + x, d);
            }
        }
    }
}

fn box_blur(img: &mut [f32], w: usize, h: usize, r: usize) {
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (a, b) = (x.saturating_sub(r), (x + r + 1).min(w));
            tmp[y * w + x] = img[y * w + a..y * w + b].iter().sum::<f32>() / (b - a) as f32;
        }
    }
    for y in 0..h {
        let (a, b) = (y.saturating_sub(r), (y + r + 1).min(h));
        for x in 0..w {
            img[y * w + x] = (a..b).map(|yy| tmp[yy * w + x]).sum::<f32>() / (b - a) as f32;
        }
    }
}

/// Typical single-page quad in a 1280x720 frame (slight perspective).
pub const SINGLE_QUAD: [(f32, f32); 4] =
    [(440.0, 50.0), (850.0, 70.0), (870.0, 670.0), (420.0, 660.0)];

/// Typical open-spread quad in a 1280x720 frame.
pub const SPREAD_QUAD: [(f32, f32); 4] = [
    (150.0, 80.0),
    (1130.0, 70.0),
    (1160.0, 650.0),
    (120.0, 660.0),
];

pub fn single_page(seed: u64, quad: [(f32, f32); 4], x_height: f32) -> Page {
    Page {
        quad,
        content: Content::Single(Layout::new(seed, x_height, x_height * 2.1)),
        paper: 212.0,
        gutter: None,
    }
}

pub fn spread(seed: u64, quad: [(f32, f32); 4], x_height: f32) -> Page {
    Page {
        quad,
        content: Content::Spread(
            Layout::new(seed, x_height, x_height * 2.1),
            Layout::new(seed + 1, x_height, x_height * 2.1),
            0.35,
        ),
        paper: 212.0,
        gutter: None,
    }
}

/// Portrait preview frame size of a phone held upright.
pub const PORTRAIT: (u32, u32) = (720, 1280);

/// The framed page of a portrait shot (slight perspective), as in the recorded sessions.
pub const PORTRAIT_PAGE: [(f32, f32); 4] = [
    (130.0, 230.0),
    (640.0, 240.0),
    (660.0, 1020.0),
    (110.0, 1010.0),
];

/// The page next to `main` on its left (`left = true`) or right, of the same size and sharing
/// the gutter edge; both pages are shaded towards the spine.
pub fn neighbour(main: &mut Page, seed: u64, left: bool, blank: bool, x_height: f32) -> Page {
    let [tl, tr, br, bl] = main.quad;
    let quad = if left {
        let width = ((tr.0 - tl.0) + (br.0 - bl.0)) / 2.0;
        [
            (tl.0 - width, tl.1 + 8.0),
            tl,
            bl,
            (bl.0 - width, bl.1 + 8.0),
        ]
    } else {
        let width = ((tr.0 - tl.0) + (br.0 - bl.0)) / 2.0;
        [
            tr,
            (tr.0 + width, tr.1 - 8.0),
            (br.0 + width, br.1 - 8.0),
            br,
        ]
    };
    main.gutter = Some((if left { 0.0 } else { 1.0 }, 0.3, 0.06));
    Page {
        quad,
        content: if blank {
            Content::Blank
        } else {
            Content::Single(Layout::new(seed, x_height, x_height * 2.1))
        },
        paper: 208.0,
        gutter: Some((if left { 1.0 } else { 0.0 }, 0.3, 0.06)),
    }
}

pub fn shifted(quad: [(f32, f32); 4], dx: f32, dy: f32) -> [(f32, f32); 4] {
    quad.map(|(x, y)| (x + dx, y + dy))
}

pub fn scaled(quad: [(f32, f32); 4], s: f32) -> [(f32, f32); 4] {
    quad.map(|(x, y)| (x * s, y * s))
}
