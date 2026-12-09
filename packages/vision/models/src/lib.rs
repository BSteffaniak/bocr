#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Frame and page geometry and quality types for bocr.
//!
//! Coordinates that cross between the low-resolution analysis stream and the
//! full-resolution still capture are **normalized** to `0.0..=1.0` of the
//! (upright) frame, so a quad found in an analysis frame maps directly onto
//! the still taken a moment later.

use serde::{Deserialize, Serialize};

/// An owned 8-bit grayscale image with tightly packed rows (luminance).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrayImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height` bytes, row-major.
    pub data: Vec<u8>,
}

impl std::fmt::Debug for GrayImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GrayImage({}x{})", self.width, self.height)
    }
}

impl GrayImage {
    /// Creates an image from packed luminance bytes.
    ///
    /// # Panics
    ///
    /// * if `data.len() != width * height`
    #[must_use]
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Self {
        assert_eq!(
            data.len(),
            width as usize * height as usize,
            "gray image buffer size mismatch"
        );
        Self {
            width,
            height,
            data,
        }
    }

    /// Creates a uniformly filled image.
    #[must_use]
    pub fn filled(width: u32, height: u32, value: u8) -> Self {
        Self::new(width, height, vec![value; width as usize * height as usize])
    }

    /// Copies a strided plane (e.g. an Android `ImageProxy` Y plane) into a packed image.
    ///
    /// # Panics
    ///
    /// * if `row_stride < width` or the buffer is too small
    #[must_use]
    pub fn from_strided(width: u32, height: u32, row_stride: u32, bytes: &[u8]) -> Self {
        assert!(row_stride >= width, "row stride smaller than width");
        let (width_usize, stride) = (width as usize, row_stride as usize);
        let mut data = Vec::with_capacity(width_usize * height as usize);
        for row in 0..height as usize {
            let start = row * stride;
            data.extend_from_slice(&bytes[start..start + width_usize]);
        }
        Self::new(width, height, data)
    }

    /// Returns the pixel at `(x, y)`.
    ///
    /// # Panics
    ///
    /// * if the coordinates are out of bounds
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> u8 {
        self.data[y as usize * self.width as usize + x as usize]
    }
}

/// Clockwise rotation, in degrees, that makes a camera frame upright.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Rotation {
    /// Already upright.
    #[default]
    None,
    /// Rotate 90 degrees clockwise.
    Cw90,
    /// Rotate 180 degrees.
    Cw180,
    /// Rotate 270 degrees clockwise.
    Cw270,
}

impl Rotation {
    /// Maps degrees (0, 90, 180, 270; others round to the nearest) to a rotation.
    #[must_use]
    pub const fn from_degrees(degrees: i32) -> Self {
        match degrees.rem_euclid(360) {
            45..135 => Self::Cw90,
            135..225 => Self::Cw180,
            225..315 => Self::Cw270,
            _ => Self::None,
        }
    }
}

/// A point in normalized frame coordinates (`0.0..=1.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    /// Horizontal position, 0 = left edge.
    pub x: f32,
    /// Vertical position, 0 = top edge.
    pub y: f32,
}

/// A quadrilateral in normalized frame coordinates.
///
/// Corners are ordered top-left, top-right, bottom-right, bottom-left (as the
/// page appears upright).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Quad {
    /// Corners: top-left, top-right, bottom-right, bottom-left.
    pub corners: [Point; 4],
}

impl Quad {
    /// The full frame.
    pub const FULL: Self = Self {
        corners: [
            Point { x: 0.0, y: 0.0 },
            Point { x: 1.0, y: 0.0 },
            Point { x: 1.0, y: 1.0 },
            Point { x: 0.0, y: 1.0 },
        ],
    };

    /// Shoelace area in normalized units (fraction of the frame).
    #[must_use]
    pub fn area(&self) -> f32 {
        let c = &self.corners;
        let mut sum = 0.0;
        for i in 0..4 {
            let (a, b) = (c[i], c[(i + 1) % 4]);
            sum += a.x.mul_add(b.y, -(b.x * a.y));
        }
        (sum / 2.0).abs()
    }
}

/// An axis-aligned rectangle in pixel coordinates (`right`/`bottom` exclusive).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rect {
    /// Left edge.
    pub left: i32,
    /// Top edge.
    pub top: i32,
    /// Right edge (exclusive).
    pub right: i32,
    /// Bottom edge (exclusive).
    pub bottom: i32,
}

impl Rect {
    /// Width in pixels.
    #[must_use]
    pub const fn width(&self) -> i32 {
        self.right - self.left
    }

    /// Height in pixels.
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.bottom - self.top
    }
}

/// Which page of the frame a region is.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub enum PageSide {
    /// A single page fills the region (one-page-at-a-time scanning).
    #[default]
    Single,
    /// The left page (verso) of an open two-page spread.
    Left,
    /// The right page (recto) of an open two-page spread.
    Right,
}

/// Image-quality measurements of one page region in one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameMetrics {
    /// Variance of the Laplacian over the text area (higher is sharper).
    pub sharpness: f32,
    /// Mean absolute luminance change from the previous frame (0-255 scale).
    pub motion: f32,
    /// Fraction of text-area pixels that are clipped highlights.
    pub glare_fraction: f32,
    /// Mean luminance of the region (0-255).
    pub brightness: f32,
    /// Whether the page's text runs off the frame border (text cut off). Paper reaching the
    /// border (margins, the book edge, a neighbouring page) does not count.
    pub clipped: bool,
    /// Estimated text x-height in pixels of the analysis frame.
    pub text_height_px: f32,
    /// Fraction of the expected text area (the text block) covered by hands, fingers or
    /// anything else in front of the page, light or dark.
    pub occlusion: f32,
    /// Fraction of the region that contains text-like structure.
    pub text_density: f32,
}

/// A capture problem, shown to the user as a hint.
///
/// Only [`Self::blocks_capture`] hints stop automatic capture. The others are
/// advice: a partial, glary or partly covered shot still adds text, and
/// several such shots of one page are stitched together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CaptureHint {
    /// Motion or blur: hold the phone still.
    HoldStill,
    /// Bright reflections over the text: tilt the phone or book.
    ReduceGlare,
    /// The page is cut off by the frame edge: move back.
    MoveBack,
    /// The text is too small to read reliably: move closer.
    MoveCloser,
    /// Something (a hand) covers part of the text.
    Occluded,
    /// The scene is too dark.
    TooDark,
}

impl CaptureHint {
    /// Whether this problem makes a shot useless (motion blur, darkness), so
    /// no still is taken while it lasts.
    #[must_use]
    pub const fn blocks_capture(self) -> bool {
        matches!(self, Self::HoldStill | Self::TooDark)
    }
}

/// One detected page region in an analysis frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionAnalysis {
    /// Which page of the frame this is.
    pub side: PageSide,
    /// Page outline, normalized to the upright frame.
    pub quad: Quad,
    /// Quality measurements.
    pub metrics: FrameMetrics,
    /// 64-bit perceptual hash of the region's content (difference hash), used to
    /// recognize the same page across frames without OCR.
    pub fingerprint: u64,
    /// Capture problems, most important first by [`CaptureHint`] order; only
    /// [`CaptureHint::blocks_capture`] ones prevent capture.
    pub hints: Vec<CaptureHint>,
}

impl RegionAnalysis {
    /// Whether the region has no problem that blocks capture.
    #[must_use]
    pub fn is_capturable(&self) -> bool {
        !self.hints.iter().any(|hint| hint.blocks_capture())
    }
}

/// Result of analyzing one analysis-stream frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameAnalysis {
    /// Frame timestamp in milliseconds (monotonic, caller-provided).
    pub timestamp_ms: u64,
    /// Upright frame width in pixels.
    pub width: u32,
    /// Upright frame height in pixels.
    pub height: u32,
    /// Whether the frame shows an open two-page spread.
    pub is_spread: bool,
    /// Mean absolute luminance change of the whole frame from the previous one
    /// (raw: large for tiny shifts of a text page; see `shift_x`/`shift_y`).
    pub global_motion: f32,
    /// Estimated horizontal camera displacement from the previous frame, in
    /// upright frame pixels.
    pub shift_x: f32,
    /// Estimated vertical camera displacement from the previous frame, in
    /// upright frame pixels.
    pub shift_y: f32,
    /// Mean absolute luminance change (0-255) left after compensating the
    /// displacement: the scene itself changed (page turned, hand moved).
    pub change: f32,
    /// Detected page regions (one, or left + right for a spread).
    pub regions: Vec<RegionAnalysis>,
}

impl FrameAnalysis {
    /// Magnitude of the camera displacement from the previous frame (upright
    /// frame pixels).
    #[must_use]
    pub fn shift(&self) -> f32 {
        self.shift_x.hypot(self.shift_y)
    }
}

/// A page cut out of a still capture, rectified and cleaned for OCR.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProcessedPage {
    /// Which page of the still this is.
    pub side: PageSide,
    /// The outline that was cut out, normalized to the still.
    pub quad: Quad,
    /// Rectified grayscale page (for storage and display).
    pub gray: GrayImage,
    /// Cleaned (normalized, deskewed, dewarped) image to feed to OCR.
    pub ocr_input: GrayImage,
    /// Skew that was removed, in degrees.
    pub skew_degrees: f32,
    /// Whether a page-curl model was applied.
    pub dewarped: bool,
    /// Estimated resolution of the rectified page in pixels per inch.
    pub estimated_ppi: u32,
    /// Quality measurements of the still region.
    pub metrics: FrameMetrics,
    /// Areas of the page hidden by something in front of it (a hand, fingers), in pixels of
    /// `gray` / `ocr_input`. Text there was not seen: it is missing from this shot, not wrong.
    #[serde(default)]
    pub occluded: Vec<PixelRect>,
}

/// An axis-aligned rectangle in pixels of an image (`right`/`bottom` exclusive).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelRect {
    /// Left edge.
    pub left: u32,
    /// Top edge.
    pub top: u32,
    /// Right edge (exclusive).
    pub right: u32,
    /// Bottom edge (exclusive).
    pub bottom: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_quad_has_unit_area() {
        assert!((Quad::FULL.area() - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn strided_copy_drops_padding() {
        let bytes = [1, 2, 9, 3, 4, 9];
        let image = GrayImage::from_strided(2, 2, 3, &bytes);
        assert_eq!(image.data, vec![1, 2, 3, 4]);
    }

    #[test]
    fn rotation_rounds_to_quadrants() {
        assert_eq!(Rotation::from_degrees(90), Rotation::Cw90);
        assert_eq!(Rotation::from_degrees(-90), Rotation::Cw270);
        assert_eq!(Rotation::from_degrees(360), Rotation::None);
    }
}
