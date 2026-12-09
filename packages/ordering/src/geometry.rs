//! Shot geometry: where a page's fused lines (and the space between and
//! around them) lie in each shot's page image.
//!
//! The common coordinate system of a page is `(u, v)`: `u` is a position in
//! fused-line units (line `i` is centered at `u = i`, the space between
//! lines `i` and `i + 1` is `i < u < i + 1`, `u < 0` is above the first
//! line), `v` the horizontal position within the text column (0 its left
//! edge, 1 its right edge). A [`Frame`] maps `(u, v)` to one shot's pixels
//! through that shot's own lines: piecewise linear between the centers of
//! the fused lines it read, extrapolated with its line pitch beyond them.

use bocr_ocr_models::{BBox, OcrLine};
use bocr_ordering_models::{FusedLine, Observation};

use crate::text::ratio;

/// What one shot shows at a point of the page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sight {
    /// Inside the shot's page image and not hidden.
    Seen,
    /// Inside the page image, under an occluded area (hand).
    Occluded,
    /// Outside the page image (off the page), or the image size is unknown.
    Outside,
}

/// One shot's frame of a page (see the module docs).
pub struct Frame<'a> {
    /// The shot.
    pub observation: &'a Observation,
    /// `(u, y)`: fused line index and the center row (pixels) of the shot's
    /// reading of it; strictly ascending in both.
    anchors: Vec<(f32, f32)>,
    /// Pixels per fused line.
    pitch: f32,
    /// Text column `(left, right)` in pixels.
    column: (f32, f32),
}

/// Center row of a box.
const fn center_y(bbox: &BBox) -> f32 {
    f32::midpoint(pixel(bbox.top), pixel(bbox.bottom))
}

/// A pixel coordinate as `f32`.
#[allow(clippy::cast_precision_loss)] // Image coordinates are far below 2^24.
const fn pixel(value: i32) -> f32 {
    value as f32
}

/// The `q`-quantile (0-1, nearest rank) of `values` (sorted in place).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)] // Indices of small vectors.
fn quantile(values: &mut [f32], q: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f32::total_cmp);
    let index = ((values.len() - 1) as f32 * q).round() as usize;
    Some(values[index.min(values.len() - 1)])
}

impl<'a> Frame<'a> {
    /// The frame of `observation` given the page's fused `lines`, or `None`
    /// when the shot's page size is unknown or it read none of the lines.
    #[must_use]
    pub fn new(observation: &'a Observation, lines: &[FusedLine]) -> Option<Self> {
        let (width, height) = observation.page_size;
        if width == 0 || height == 0 {
            return None;
        }
        let mut anchors: Vec<(f32, f32)> = Vec::new();
        for (index, line) in lines.iter().enumerate() {
            let rows: Vec<f32> = line
                .readings
                .iter()
                .filter(|reading| reading.observation == observation.id)
                .filter_map(|reading| observation.body.get(usize::try_from(reading.line).ok()?))
                .map(|read| center_y(&read.bbox))
                .collect();
            if rows.is_empty() {
                continue;
            }
            let y = rows.iter().sum::<f32>() / ratio(rows.len(), 1);
            // Keep the anchors monotone (a misaligned reading is skipped).
            if anchors.last().is_none_or(|&(_, last)| y > last) {
                anchors.push((ratio(index, 1), y));
            }
        }
        if anchors.is_empty() {
            return None;
        }
        let mut pitches: Vec<f32> = anchors
            .windows(2)
            .filter(|pair| pair[1].0 - pair[0].0 <= 3.0)
            .map(|pair| (pair[1].1 - pair[0].1) / (pair[1].0 - pair[0].0))
            .collect();
        let mut heights: Vec<f32> = observation
            .body
            .iter()
            .map(|line| pixel(line.bbox.height()))
            .filter(|h| *h > 0.0)
            .collect();
        let pitch = quantile(&mut pitches, 0.5)
            .or_else(|| quantile(&mut heights, 0.5).map(|h| h * 1.3))
            .unwrap_or(1.0)
            .max(1.0);
        Some(Self {
            observation,
            anchors,
            pitch,
            column: column(
                &observation.body,
                pixel(i32::try_from(width).unwrap_or(i32::MAX)),
            ),
        })
    }

    /// The shot's page image size in pixels.
    #[must_use]
    pub fn size(&self) -> (f32, f32) {
        let (width, height) = self.observation.page_size;
        (
            pixel(i32::try_from(width).unwrap_or(i32::MAX)),
            pixel(i32::try_from(height).unwrap_or(i32::MAX)),
        )
    }

    /// Pixels per fused line.
    #[must_use]
    pub const fn pitch(&self) -> f32 {
        self.pitch
    }

    /// The fused lines the shot read nearest above and below position `u`
    /// (excluding `u` itself): their `(u, y)`.
    #[must_use]
    pub fn around(&self, u: f32) -> Option<((f32, f32), (f32, f32))> {
        let below = self.anchors.partition_point(|a| a.0 <= u + 0.25);
        let above = self.anchors.partition_point(|a| a.0 < u - 0.25);
        let upper = *self.anchors.get(above.checked_sub(1)?)?;
        let lower = *self.anchors.get(below)?;
        Some((upper, lower))
    }

    /// The first and last fused line positions the shot read.
    #[must_use]
    pub fn read_range(&self) -> (f32, f32) {
        let first = self.anchors.first().map_or(0.0, |a| a.0);
        let last = self.anchors.last().map_or(0.0, |a| a.0);
        (first, last)
    }

    /// Row (pixels) of position `u`.
    #[must_use]
    pub fn y_at(&self, u: f32) -> f32 {
        let anchors = &self.anchors;
        let (first, last) = (anchors[0], anchors[anchors.len() - 1]);
        if u <= first.0 {
            return (u - first.0).mul_add(self.pitch, first.1);
        }
        if u >= last.0 {
            return (u - last.0).mul_add(self.pitch, last.1);
        }
        let next = anchors.partition_point(|a| a.0 <= u);
        let (a, b) = (anchors[next - 1], anchors[next]);
        (u - a.0).mul_add((b.1 - a.1) / (b.0 - a.0), a.1)
    }

    /// Column (pixels) of position `v`.
    #[must_use]
    pub fn x_at(&self, v: f32) -> f32 {
        v.mul_add(self.column.1 - self.column.0, self.column.0)
    }

    /// Position `v` of column `x` (pixels).
    #[must_use]
    pub fn v_at(&self, x: f32) -> f32 {
        (x - self.column.0) / (self.column.1 - self.column.0)
    }

    /// What the shot shows at `(u, v)`.
    #[must_use]
    pub fn sight(&self, u: f32, v: f32) -> Sight {
        let (x, y) = (self.x_at(v), self.y_at(u));
        let (width, height) = self.size();
        if x < 0.0 || y < 0.0 || x > width || y > height {
            return Sight::Outside;
        }
        let hidden = self.observation.occluded.iter().any(|bbox| {
            x >= pixel(bbox.left)
                && x <= pixel(bbox.right)
                && y >= pixel(bbox.top)
                && y <= pixel(bbox.bottom)
        });
        if hidden { Sight::Occluded } else { Sight::Seen }
    }
}

/// Text column `(left, right)` in pixels of a shot's lines: the lower
/// quartile of the left edges of lines not cut at their start and the upper
/// quartile of the right edges of lines not cut at their end (indents and
/// paragraph ends do not count), falling back to all lines and then to the
/// whole image `width`.
fn column(body: &[OcrLine], width: f32) -> (f32, f32) {
    let edge = |uncut: &dyn Fn(&OcrLine) -> bool, of: &dyn Fn(&OcrLine) -> f32, q: f32| {
        let mut values: Vec<f32> = body.iter().filter(|line| uncut(line)).map(of).collect();
        if values.is_empty() {
            values = body.iter().map(of).collect();
        }
        quantile(&mut values, q)
    };
    let left = edge(&|line| !line.cut_start, &|line| pixel(line.bbox.left), 0.25);
    let right = edge(&|line| !line.cut_end, &|line| pixel(line.bbox.right), 0.75);
    match (left, right) {
        (Some(left), Some(right)) if right - left >= 1.0 => (left, right),
        _ => (0.0, width.max(1.0)),
    }
}
