//! Occluder detection: hands, fingers and other objects in front of a rectified page.

// Pixel math: coordinates are bounded by image dimensions (far below 2^24), so the int/float
// conversions here cannot lose meaningful precision.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use bocr_vision_models::GrayImage;

use crate::imaging::{Labels, dilate, erode, label_components};
use crate::metrics::{ink_half_window, ink_mask};

/// Cell grid statistics of a page.
pub struct Grid {
    pub gw: usize,
    pub gh: usize,
    pub cell: usize,
    /// Mean brightness of non-ink pixels (NaN when a cell is all ink).
    pub tone: Vec<f32>,
    /// Whether a cell holds printed text.
    pub text: Vec<bool>,
    /// Paper level expected at each cell (interpolated from text cells).
    pub paper: Vec<f32>,
}

/// Builds the cell grid of a page image.
fn grid(image: &GrayImage, ink: &[u8], labels: &Labels) -> Grid {
    let (w, h) = (image.width as usize, image.height as usize);
    let cell = (w / 48).max(4);
    let (gw, gh) = (w.div_ceil(cell), h.div_ceil(cell));
    let max_height = ((h as f32 * 0.03) as u32).max(3);
    let max_width = (w as u32 / 5).max(3);
    let is_text: Vec<bool> = labels
        .components
        .iter()
        .map(|c| c.area >= 3 && (2..=max_height).contains(&c.height()) && c.width() <= max_width)
        .collect();
    let near_ink = dilate(ink, w, h, 1);
    let mut sum = vec![0f32; gw * gh];
    let mut count = vec![0u32; gw * gh];
    let mut text_pixels = vec![0u32; gw * gh];
    for y in 0..h {
        let row = (y / cell) * gw;
        for x in 0..w {
            let i = y * w + x;
            let c = row + x / cell;
            let label = labels.labels[i];
            if label != 0 && is_text[label as usize - 1] {
                text_pixels[c] += 1;
            }
            if near_ink[i] == 0 {
                sum[c] += f32::from(image.data[i]);
                count[c] += 1;
            }
        }
    }
    let tone: Vec<f32> = sum
        .iter()
        .zip(&count)
        .map(|(&s, &n)| if n >= 4 { s / n as f32 } else { f32::NAN })
        .collect();
    let text: Vec<bool> = text_pixels.iter().map(|&n| n >= 2).collect();
    let paper = interpolate_paper(&tone, &text, gw, gh);
    Grid {
        gw,
        gh,
        cell,
        tone,
        text,
        paper,
    }
}

/// Paper level per cell: average tone of text cells nearby (growing the window until enough
/// are found). Text cells are certainly paper; blank cells may be paper or an occluder.
fn interpolate_paper(tone: &[f32], text: &[bool], gw: usize, gh: usize) -> Vec<f32> {
    let stride = gw + 1;
    let mut sums = vec![0f64; stride * (gh + 1)];
    let mut counts = vec![0u32; stride * (gh + 1)];
    for y in 0..gh {
        for x in 0..gw {
            let i = y * gw + x;
            let (v, n) = if text[i] && tone[i].is_finite() {
                (f64::from(tone[i]), 1)
            } else {
                (0.0, 0)
            };
            let o = (y + 1) * stride + x + 1;
            sums[o] = v + sums[o - 1] + sums[o - stride] - sums[o - stride - 1];
            counts[o] = n + counts[o - 1] + counts[o - stride] - counts[o - stride - 1];
        }
    }
    let total_count = counts[gh * stride + gw];
    let global = if total_count > 0 {
        (sums[gh * stride + gw] / f64::from(total_count)) as f32
    } else {
        let mut finite: Vec<f32> = tone.iter().copied().filter(|t| t.is_finite()).collect();
        finite.sort_by(f32::total_cmp);
        finite.get(finite.len() * 3 / 4).copied().unwrap_or(0.0)
    };
    let mut paper = vec![global; gw * gh];
    for y in 0..gh {
        for x in 0..gw {
            for radius in [2usize, 4, 8, 16] {
                let (x0, x1) = (x.saturating_sub(radius), (x + radius + 1).min(gw));
                let (y0, y1) = (y.saturating_sub(radius), (y + radius + 1).min(gh));
                let at = |xx: usize, yy: usize| yy * stride + xx;
                let n = counts[at(x1, y1)] + counts[at(x0, y0)]
                    - counts[at(x0, y1)]
                    - counts[at(x1, y0)];
                if n >= 6 {
                    let s =
                        sums[at(x1, y1)] + sums[at(x0, y0)] - sums[at(x0, y1)] - sums[at(x1, y0)];
                    paper[y * gw + x] = (s / f64::from(n)) as f32;
                    break;
                }
            }
        }
    }
    paper
}

/// Width at which occluders are searched for: cells are ~7 px, fingers 40+ px wide.
pub const OCCLUSION_WIDTH: u32 = 320;

/// Residual (|tone - paper|) from which a blank cell may be an occluder.
const MIN_RESIDUAL: f32 = 14.0;

/// Largest share of an occluder's cells within the edge band of the page (more: edge shading
/// or background at an outline corner).
const MAX_EDGE_FRACTION: f32 = 0.6;

/// Largest share of an occluder's cells next to (8-neighbourhood) a cell with print; more is
/// blurred print or shading over text, not a hand. Recorded hands: 0.15-0.46 (small pieces up
/// to 0.77), blurred print: 0.93-0.99.
const MAX_PRINT_ADJACENT: f32 = 0.75;

/// Share of cells next to print above which a narrow, tall component is shading along the
/// gutter or page edge (recorded: 0.52-0.98) rather than a finger lying across the lines.
const BAND_PRINT_ADJACENT: f32 = 0.4;

/// Occluders found on a page.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Occluders {
    /// Boxes `(left, top, right, bottom)` in pixels of the analyzed image (exclusive ends).
    pub boxes: Vec<(usize, usize, usize, usize)>,
    /// Fraction of the text block (the expected text area) covered by occluders.
    pub fraction: f32,
}

/// Finds hands, fingers and other objects in front of a rectified page.
///
/// A blank cell is an occluder candidate when its tone differs from the paper level expected
/// there (interpolated from nearby cells with print, which are certainly paper) by at least
/// [`MIN_RESIDUAL`], or when it holds no paper at all. Candidates must start inside the text
/// block, where blank paper is limited to word and paragraph gaps that match the paper tone;
/// from there they grow into the margins. Blank margins alone never count (their lighting
/// varies freely), nor do thin full-length strips (a gutter or fold line).
pub fn find_occluders(image: &GrayImage) -> Occluders {
    let (w, h) = (image.width as usize, image.height as usize);
    let ink = ink_mask(image, ink_half_window(w, h));
    let labels = label_components(&ink, w, h, true);
    find_occluders_with(image, &ink, &labels)
}

/// [`find_occluders`] with the page's ink mask (`ink_mask` with `ink_half_window`) and its
/// 8-connected components already computed.
pub fn find_occluders_with(image: &GrayImage, ink: &[u8], labels: &Labels) -> Occluders {
    let (width, height) = (image.width as usize, image.height as usize);
    if width < 32 || height < 32 {
        return Occluders::default();
    }
    let cells = grid(image, ink, labels);
    let Some(block) = text_block(&cells) else {
        return Occluders::default();
    };
    let grown = grow(&cells, block);
    let mask = select(&cells, &grown, block);
    let (boxes, covered) = strip_boxes(&mask, &cells, width, height);
    let (bx0, by0, bx1, by1) = block;
    let block_cells = ((bx1 - bx0) * (by1 - by0)).max(1);
    Occluders {
        boxes,
        fraction: (covered as f32 / block_cells as f32).min(1.0),
    }
}

/// Cell bounds `(x0, y0, x1, y1)` (exclusive ends) of the text block.
type Block = (usize, usize, usize, usize);

/// Occluder cells grown from seeds inside the text block (1 = occluder).
///
/// Hysteresis: seeds need a clear deviation from the paper inside the text block; an occluder
/// then grows through weaker deviations there (lit skin can be close to the paper tone) and
/// through clear ones in the margins (whose lighting varies more).
fn grow(cells: &Grid, (bx0, by0, bx1, by1): Block) -> Vec<u8> {
    let (gw, gh) = (cells.gw, cells.gh);
    let in_block = |i: usize| {
        let (x, y) = (i % gw, i / gw);
        (bx0..bx1).contains(&x) && (by0..by1).contains(&y)
    };
    // How far a blank cell is from paper, in units of MIN_RESIDUAL (no paper at all: far).
    let deviation = |i: usize| {
        if cells.text[i] {
            0.0
        } else if cells.tone[i].is_finite() {
            (cells.tone[i] - cells.paper[i]).abs() / MIN_RESIDUAL
        } else {
            f32::INFINITY
        }
    };
    let seed_mask: Vec<u8> = (0..gw * gh)
        .map(|i| u8::from(deviation(i) >= 1.0 && in_block(i)))
        .collect();
    let extends: Vec<bool> = (0..gw * gh)
        .map(|i| deviation(i) >= if in_block(i) { 0.5 } else { 1.0 })
        .collect();
    let seeds = label_components(&seed_mask, gw, gh, false);
    let min_seed = ((gw * gh) as f32 * 0.002).max(6.0) as u32;
    let mut grown = vec![0u8; gw * gh];
    let mut stack: Vec<usize> = Vec::new();
    for (i, &label) in seeds.labels.iter().enumerate() {
        if label != 0 && seeds.components[label as usize - 1].area >= min_seed {
            grown[i] = 1;
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        let (x, y) = (i % gw, i / gw);
        let neighbours = [
            (x > 0).then(|| i - 1),
            (x + 1 < gw).then(|| i + 1),
            (y > 0).then(|| i - gw),
            (y + 1 < gh).then(|| i + gw),
        ];
        for j in neighbours.into_iter().flatten() {
            if grown[j] == 0 && extends[j] {
                grown[j] = 1;
                stack.push(j);
            }
        }
    }
    grown
}

/// The occluder cells that hide text: grown cells where text lines run, without small specks,
/// thin lines and strips along the page edges; small gaps closed and holes filled.
fn select(cells: &Grid, grown: &[u8], (_, by0, _, by1): Block) -> Vec<u8> {
    let (gw, gh) = (cells.gw, cells.gh);
    // Margin structures attached to a hand (edge shading, background) are cut off here.
    let spans = local_spans(cells, (gh / 8).max(3));
    let near_text = |i: usize| {
        let (x, y) = (i % gw, i / gw);
        let (sx0, sx1) = spans[y];
        x + 1 >= sx0 && x < sx1 + 1 && y + 2 >= by0 && y < by1 + 2
    };
    let relevant: Vec<u8> = (0..gw * gh)
        .map(|i| u8::from(grown[i] != 0 && near_text(i)))
        .collect();
    let components = label_components(&relevant, gw, gh, false);
    let min_area = ((gw * gh) as f32 * 0.004).max(10.0) as u32;
    let band = (gw * 6 / 100).max(4);
    let mut edge_cells = vec![0u32; components.components.len()];
    for (i, &label) in components.labels.iter().enumerate() {
        let (x, y) = (i % gw, i / gw);
        if label != 0 && (x < band || y < band || x + band >= gw || y + band >= gh) {
            edge_cells[label as usize - 1] += 1;
        }
    }
    let mut near_print = vec![0u32; components.components.len()];
    for (i, &label) in components.labels.iter().enumerate() {
        if label == 0 {
            continue;
        }
        let (x, y) = (i % gw, i / gw);
        let mut adjacent = false;
        for yy in y.saturating_sub(1)..(y + 2).min(gh) {
            for xx in x.saturating_sub(1)..(x + 2).min(gw) {
                adjacent |= cells.text[yy * gw + xx];
            }
        }
        near_print[label as usize - 1] += u32::from(adjacent);
    }
    let block_height = by1.saturating_sub(by0).max(1);
    let keep: Vec<bool> = components
        .components
        .iter()
        .zip(edge_cells.iter().zip(&near_print))
        .map(|(c, (&edge, &print))| {
            let area = c.area as f32;
            let thin = c.width() <= 2 || c.height() <= 2;
            // Shading along the gutter or a page edge, or background at an outline corner.
            let edge_strip = edge as f32 > MAX_EDGE_FRACTION * area;
            // A hand is a solid blob hiding whole stretches of lines: much of it is away from
            // any print. Blurred print and shading over the text leave blank cells between
            // lines and words, next to print.
            let print = print as f32 / area;
            let between_print = print > MAX_PRINT_ADJACENT;
            // A narrow band along the page over much of the text height, between line starts
            // or ends: gutter or curl shading, or the dark margin next to the text.
            let band = 5 * c.height() as usize >= 2 * block_height
                && 5 * c.width() as usize <= gw
                && print > BAND_PRINT_ADJACENT;
            c.area >= min_area && !thin && !edge_strip && !between_print && !band
        })
        .collect();
    let mask: Vec<u8> = components
        .labels
        .iter()
        .map(|&label| u8::from(label != 0 && keep[label as usize - 1]))
        .collect();
    // Lit skin can match the paper tone in places: close small gaps and fill holes.
    let mut mask = fill_holes(&erode(&dilate(&mask, gw, gh, 2), gw, gh, 2), gw, gh);
    for (i, m) in mask.iter_mut().enumerate() {
        *m &= u8::from(near_text(i));
    }
    mask
}

/// Boxes (pixels of a `width x height` image) around each occluder, one per horizontal strip
/// of cells so a slanted hand is followed in steps; and the number of occluder cells.
fn strip_boxes(
    mask: &[u8],
    cells: &Grid,
    width: usize,
    height: usize,
) -> (Vec<(usize, usize, usize, usize)>, usize) {
    let (gw, gh, cell) = (cells.gw, cells.gh, cells.cell);
    let components = label_components(mask, gw, gh, false);
    let strip = (gh / 16).max(2);
    let mut covered = 0usize;
    let mut boxes = Vec::new();
    for label in 1..=components.components.len() as u32 {
        for top in (0..gh).step_by(strip) {
            let mut bbox: Option<(usize, usize, usize, usize)> = None;
            for y in top..(top + strip).min(gh) {
                for x in 0..gw {
                    if components.labels[y * gw + x] == label {
                        covered += 1;
                        bbox = Some(bbox.map_or((x, y, x, y), |(x0, y0, x1, y1)| {
                            (x0.min(x), y0.min(y), x1.max(x), y1.max(y))
                        }));
                    }
                }
            }
            if let Some((x0, y0, x1, y1)) = bbox {
                // One cell of margin: half-covered words at the edge are hidden too.
                boxes.push((
                    x0.saturating_sub(1) * cell,
                    y0.saturating_sub(1) * cell,
                    ((x1 + 2) * cell).min(width),
                    ((y1 + 2) * cell).min(height),
                ));
            }
        }
    }
    (boxes, covered)
}

/// Per cell row, the columns `[x0, x1)` spanned by text cells within `radius` rows (empty
/// `(0, 0)` when there are none): where text lines run, so an occluder there hides text.
fn local_spans(g: &Grid, radius: usize) -> Vec<(usize, usize)> {
    let rows: Vec<Option<(usize, usize)>> = (0..g.gh)
        .map(|y| {
            let row = &g.text[y * g.gw..(y + 1) * g.gw];
            let first = row.iter().position(|&t| t)?;
            let last = row.iter().rposition(|&t| t)?;
            Some((first, last + 1))
        })
        .collect();
    (0..g.gh)
        .map(|y| {
            rows[y.saturating_sub(radius)..(y + radius + 1).min(g.gh)]
                .iter()
                .flatten()
                .fold(None, |acc: Option<(usize, usize)>, &(a, b)| {
                    Some(acc.map_or((a, b), |(x0, x1)| (x0.min(a), x1.max(b))))
                })
                .unwrap_or((0, 0))
        })
        .collect()
}

/// Sets background regions of a mask that do not reach the border.
fn fill_holes(mask: &[u8], w: usize, h: usize) -> Vec<u8> {
    let background: Vec<u8> = mask.iter().map(|&m| u8::from(m == 0)).collect();
    let labels = label_components(&background, w, h, false);
    mask.iter()
        .zip(&labels.labels)
        .map(|(&m, &label)| {
            u8::from(
                m != 0
                    || (label != 0 && !labels.components[label as usize - 1].touches_border(w, h)),
            )
        })
        .collect()
}

/// Cell bounds `[x0, x1) x [y0, y1)` of the text block (robust extent of the text cells).
fn text_block(g: &Grid) -> Option<Block> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (i, &t) in g.text.iter().enumerate() {
        if t {
            xs.push(i % g.gw);
            ys.push(i / g.gw);
        }
    }
    if xs.len() < 20 {
        return None;
    }
    xs.sort_unstable();
    ys.sort_unstable();
    let n = xs.len();
    let (lo, hi) = (n / 100, n - 1 - n / 100);
    Some((xs[lo], ys[lo], xs[hi] + 1, ys[hi] + 1))
}
