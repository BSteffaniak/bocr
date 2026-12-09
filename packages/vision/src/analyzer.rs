//! Live analysis of camera frames: page regions, quality metrics and capture hints.

// Pixel math: coordinates are bounded by image dimensions (far below 2^24), so the int/float
// conversions here cannot lose meaningful precision.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use bocr_vision_models::{
    CaptureHint, FrameAnalysis, FrameMetrics, GrayImage, PageSide, Quad, RegionAnalysis,
};

use crate::clip::text_clipped;
use crate::detect::{Corners, detect_small, normalize};
use crate::imaging::{Homography, downscale, quad_size, warp_quad};
use crate::metrics::{analyze_region, text_height};
use crate::motion::{Shift, estimate_shift};

/// Thresholds for detection and capture hints.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalyzerConfig {
    /// Frames are area-downscaled to this width before analysis (default 480).
    pub analysis_width: u32,
    /// Minimum bright-paper area, as a fraction of the frame, to count as a page outline
    /// (default 0.06); otherwise the text block is used.
    pub min_page_area: f32,
    /// Outline width/height ratio from which a gutter is searched for (default 1.15).
    pub spread_min_aspect: f32,
    /// Outline width/height ratio up to which a gutter is searched for (default 2.2).
    pub spread_max_aspect: f32,
    /// Minimum depth (0-255 luminance) of the central shading valley that marks a gutter
    /// (default 10). A text-free central band (ink below 20% of the side bands) also counts.
    pub gutter_min_shading: f32,
    /// [`CaptureHint::HoldStill`] when the camera moved more than this many frame pixels
    /// since the previous frame (default 8 at 1280 px wide; a held phone trembles by 1-3).
    pub max_shift_px: f32,
    /// Largest frame-to-frame displacement measured, in analysis pixels (default 16); faster
    /// motion saturates.
    pub max_measured_shift: usize,
    /// [`CaptureHint::HoldStill`] when the region has text and its contrast-normalized
    /// sharpness (variance of the Laplacian over the text area at analysis resolution, scaled
    /// to a reference ink/paper contrast) is below this (default 120). Only gross blur: on
    /// real previews sharpness depends on text size and zoom far more than on focus (steady
    /// frames of two recorded sessions: p1 150-205, p10 ~460, median 730-2250; moving frames:
    /// p10 67-94, median 330-570), so motion comes from the measured shift; the capture
    /// controller waits for the sharpest frame of a steady view, and the still is focused
    /// separately. Synthetic print: sharp ~4600, 7 px box blur ~1200, 9 px ~800.
    pub min_sharpness: f32,
    /// [`CaptureHint::ReduceGlare`] when more than this fraction of the region is clipped
    /// highlights `>= 250` (default 0.03). Advice only: other shots fill in the text.
    pub max_glare_fraction: f32,
    /// [`CaptureHint::TooDark`] when the region mean luminance is below this (default 50).
    pub min_brightness: f32,
    /// [`CaptureHint::Occluded`] when hands, fingers or other objects in front of the page
    /// (dark or light: anything whose tone differs from the paper over the text block) cover
    /// more than this fraction of the region (default 0.05). Advice only (fingers holding the
    /// book are normal; other shots fill in what they cover).
    pub max_occlusion: f32,
    /// [`CaptureHint::MoveBack`] when the page's text lies within this fraction of the frame
    /// border, i.e. text runs off the frame (default 0.015). Paper reaching the border (a page
    /// held close, the book edge, a neighbouring page) does not count. Advice only: partial
    /// shots of a page are stitched together.
    pub clip_margin: f32,
    /// Width in pixels of the still capture the frame previews (default 4000); used to
    /// extrapolate the text height.
    pub still_width: u32,
    /// [`CaptureHint::MoveCloser`] when the extrapolated still text height
    /// (`text_height_px * still_width / frame_width`) is below this (default 14). Advice only.
    pub min_still_text_height: f32,
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            analysis_width: 480,
            min_page_area: 0.06,
            spread_min_aspect: 1.15,
            spread_max_aspect: 2.2,
            gutter_min_shading: 10.0,
            max_shift_px: 8.0,
            max_measured_shift: 16,
            min_sharpness: 120.0,
            max_glare_fraction: 0.03,
            min_brightness: 50.0,
            max_occlusion: 0.05,
            clip_margin: 0.015,
            still_width: 4000,
            min_still_text_height: 14.0,
        }
    }
}

/// Minimum text-like components before sharpness and text size are judged.
const MIN_TEXT_COMPONENTS: usize = 5;

/// Stateful per-frame analyzer (keeps the previous downscaled frame for motion).
#[derive(Clone, Debug)]
pub struct FrameAnalyzer {
    config: AnalyzerConfig,
    previous: Option<GrayImage>,
}

impl FrameAnalyzer {
    /// Creates an analyzer.
    #[must_use]
    pub const fn new(config: AnalyzerConfig) -> Self {
        Self {
            config,
            previous: None,
        }
    }

    /// The configuration in use.
    #[must_use]
    pub const fn config(&self) -> &AnalyzerConfig {
        &self.config
    }

    /// Forgets the previous frame (motion restarts at 0).
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Analyzes one upright frame: detects page regions and measures their quality.
    ///
    /// `metrics.text_height_px` is expressed in pixels of `frame` (not of the downscaled
    /// analysis image), so callers can extrapolate it to the still.
    pub fn analyze(&mut self, frame: &GrayImage, timestamp_ms: u64) -> FrameAnalysis {
        let small = downscale(frame, self.config.analysis_width);
        let previous = self
            .previous
            .take()
            .filter(|p| p.width == small.width && p.height == small.height);
        let global_motion = previous.as_ref().map_or(0.0, |p| {
            mean_abs_diff(
                p,
                &small,
                (0, 0, small.width as usize, small.height as usize),
            )
        });
        let shift = previous.as_ref().map_or_else(Shift::default, |p| {
            estimate_shift(p, &small, self.config.max_measured_shift)
        });
        let to_frame = frame.width as f32 / small.width.max(1) as f32;
        let (shift_x, shift_y) = (shift.dx * to_frame, shift.dy * to_frame);
        let moving = shift_x.hypot(shift_y) > self.config.max_shift_px;
        let detection = detect_small(&small, &self.config);
        let regions = detection
            .regions
            .iter()
            .map(|(side, corners)| {
                self.region(&small, previous.as_ref(), *side, corners, frame, moving)
            })
            .collect();
        self.previous = Some(small);
        FrameAnalysis {
            timestamp_ms,
            width: frame.width,
            height: frame.height,
            is_spread: detection.is_spread,
            global_motion,
            shift_x,
            shift_y,
            change: shift.change,
            regions,
        }
    }

    fn region(
        &self,
        small: &GrayImage,
        previous: Option<&GrayImage>,
        side: PageSide,
        corners: &Corners,
        frame: &GrayImage,
        moving: bool,
    ) -> RegionAnalysis {
        let (qw, qh) = quad_size(corners);
        let rect = warp_quad(
            small,
            corners,
            (qw.round() as usize).max(8),
            (qh.round() as usize).max(8),
        );
        let stats = analyze_region(&rect, true);
        let quad = normalize(corners, small);
        let mut metrics = stats.metrics;
        let to_frame = frame.width as f32 / small.width.max(1) as f32;
        metrics.text_height_px =
            frame_text_height(frame, small, corners).unwrap_or(metrics.text_height_px * to_frame);
        metrics.clipped = text_clipped(small, corners, self.config.clip_margin);
        metrics.motion = previous.map_or(0.0, |p| mean_abs_diff(p, small, bounds(corners, small)));
        let has_text = stats.text_components >= MIN_TEXT_COMPONENTS;
        let still_text_height =
            metrics.text_height_px * self.config.still_width as f32 / frame.width.max(1) as f32;
        let hints = hints(&self.config, &metrics, moving, has_text, still_text_height);
        log::trace!(
            "vision.analyze.region side={side:?} sharpness={:.0} motion={:.1} glare={:.3} \
             text_h={:.1} density={:.2} occlusion={:.3} hints={hints:?}",
            metrics.sharpness,
            metrics.motion,
            metrics.glare_fraction,
            metrics.text_height_px,
            metrics.text_density,
            metrics.occlusion,
        );
        RegionAnalysis {
            side,
            quad,
            metrics,
            fingerprint: stats.fingerprint,
            hints,
        }
    }
}

impl Default for FrameAnalyzer {
    fn default() -> Self {
        Self::new(AnalyzerConfig::default())
    }
}

/// Side of the full-resolution centre patch used to measure text height.
const TEXT_PATCH_MAX: f32 = 256.0;

/// Median text-component height measured on a full-resolution patch (centre 40% of the
/// region, at most 256 px square) of the frame: the downscaled image is too coarse for the
/// small text of a spread. `None` when the patch holds too little text.
fn frame_text_height(frame: &GrayImage, small: &GrayImage, corners: &Corners) -> Option<f32> {
    if frame.width == small.width {
        return None;
    }
    let sx = frame.width as f32 / small.width.max(1) as f32;
    let sy = frame.height as f32 / small.height.max(1) as f32;
    let frame_corners = corners.map(|(x, y)| (x * sx, y * sy));
    let map = Homography::square_to_quad(&frame_corners)?;
    let (qw, qh) = quad_size(&frame_corners);
    let (pw, ph) = (
        (qw * 0.4).min(TEXT_PATCH_MAX),
        (qh * 0.4).min(TEXT_PATCH_MAX),
    );
    if pw < 16.0 || ph < 16.0 {
        return None;
    }
    let (fu, fv) = (pw / qw / 2.0, ph / qh / 2.0);
    let patch_corners = [
        map.map(0.5 - fu, 0.5 - fv),
        map.map(0.5 + fu, 0.5 - fv),
        map.map(0.5 + fu, 0.5 + fv),
        map.map(0.5 - fu, 0.5 + fv),
    ];
    let patch = warp_quad(frame, &patch_corners, pw as usize, ph as usize);
    let half_window = ((pw.min(ph) / 16.0) as usize).clamp(4, 40);
    let (height, count) = text_height(&patch, half_window);
    (count >= MIN_TEXT_COMPONENTS).then_some(height)
}

fn hints(
    config: &AnalyzerConfig,
    metrics: &FrameMetrics,
    moving: bool,
    has_text: bool,
    still_text_height: f32,
) -> Vec<CaptureHint> {
    let mut hints = Vec::new();
    if moving || (has_text && metrics.sharpness < config.min_sharpness) {
        hints.push(CaptureHint::HoldStill);
    }
    if metrics.glare_fraction > config.max_glare_fraction {
        hints.push(CaptureHint::ReduceGlare);
    }
    if metrics.clipped {
        hints.push(CaptureHint::MoveBack);
    }
    if has_text && still_text_height < config.min_still_text_height {
        hints.push(CaptureHint::MoveCloser);
    }
    if metrics.occlusion > config.max_occlusion {
        hints.push(CaptureHint::Occluded);
    }
    if metrics.brightness < config.min_brightness {
        hints.push(CaptureHint::TooDark);
    }
    hints
}

/// Whether any corner of a normalized quad lies within `margin` of the frame border.
#[must_use]
pub fn touches_border(quad: &Quad, margin: f32) -> bool {
    quad.corners
        .iter()
        .any(|p| p.x <= margin || p.y <= margin || p.x >= 1.0 - margin || p.y >= 1.0 - margin)
}

fn bounds(corners: &Corners, image: &GrayImage) -> (usize, usize, usize, usize) {
    let (w, h) = (image.width as f32, image.height as f32);
    let xs = corners.map(|c| c.0.clamp(0.0, w));
    let ys = corners.map(|c| c.1.clamp(0.0, h));
    let min = |v: [f32; 4]| v.iter().copied().fold(f32::INFINITY, f32::min) as usize;
    let max = |v: [f32; 4]| v.iter().copied().fold(0.0, f32::max).ceil() as usize;
    (min(xs), min(ys), max(xs), max(ys))
}

/// Mean absolute difference over a box, sampling every second pixel in both directions.
fn mean_abs_diff(
    a: &GrayImage,
    b: &GrayImage,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
) -> f32 {
    let w = a.width as usize;
    let (mut sum, mut count) = (0u64, 0u64);
    for y in (y0..y1.min(a.height as usize)).step_by(2) {
        let row = y * w;
        for x in (x0..x1.min(w)).step_by(2) {
            sum += u64::from(a.data[row + x].abs_diff(b.data[row + x]));
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum as f32 / count as f32
    }
}
