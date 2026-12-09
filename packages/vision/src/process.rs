//! Still-capture processing: cut out, rectify and clean each page for OCR.

// Pixel math: image dimensions are far below 2^24, so the int/float conversions here cannot
// lose meaningful precision.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use bcode_tesseract_ocr::leptonica;
use bocr_vision_models::{FrameMetrics, GrayImage, PageSide, PixelRect, ProcessedPage, Quad};

use crate::VisionError;
use crate::analyzer::AnalyzerConfig;
use crate::clip::text_clipped;
use crate::detect::{detect_pages, normalize, to_pixels};
use crate::edges::uncut;
use crate::imaging::{downscale, quad_size, warp_quad};
use crate::metrics::analyze_region;
use crate::occlusion::{OCCLUSION_WIDTH, find_occluders};

/// Options for [`process_still`].
// Each bool is an independent pipeline toggle that callers set directly (part of the crate
// contract), so an enum or bitflags would only obscure them.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessConfig {
    /// Apply Leptonica's text-line page-curl model to the grayscale page (default true).
    pub dewarp: bool,
    /// Sauvola-binarize the OCR input (default false). Tesseract's LSTM recognizer reads the
    /// background-normalized grayscale far better than a binarized page on phone photos:
    /// binarization breaks thin or blurred strokes (evaluation in `bocr_ocr`'s
    /// `tests/eval.rs`: word error rate 23% -> 2% on blurred, noisy handheld shots, 40% -> 1%
    /// on defocused ones, unchanged on clean pages).
    pub binarize: bool,
    /// Detect and remove skew with Leptonica (default true).
    pub deskew: bool,
    /// Flatten uneven illumination before dewarp/binarization (default true).
    pub background_normalize: bool,
    /// Rectified pages taller than this are scaled down (default 3000).
    pub max_page_height: u32,
    /// Physical page height used to estimate resolution (default 6.9 in, a paperback).
    pub page_height_inches: f32,
    /// Sauvola window half size in pixels; 0 picks `clamp(height / 120, 8, 32)` (default 0).
    pub sauvola_window_half_size: u32,
    /// Sauvola `k` factor (default 0.34).
    pub sauvola_factor: f32,
    /// Metrics are computed on a copy at most this tall, then scaled back (default 1600).
    pub metrics_max_height: u32,
    /// Margin (fraction of the still) within which text counts as running off the still
    /// (`metrics.clipped`, default 0.015).
    pub clip_margin: f32,
}

impl Default for ProcessConfig {
    fn default() -> Self {
        Self {
            dewarp: true,
            binarize: false,
            deskew: true,
            background_normalize: true,
            max_page_height: 3000,
            page_height_inches: 6.9,
            sauvola_window_half_size: 0,
            sauvola_factor: 0.34,
            metrics_max_height: 1600,
            clip_margin: 0.015,
        }
    }
}

/// Cuts each region out of a full-resolution still, perspective-rectifies it and cleans it
/// for OCR.
///
/// When `regions` is empty, pages are detected on the still itself. A given region whose left
/// or right side cuts through the first or last letters of the lines (it was chosen on a
/// preview, and the camera moved a little before the still) has that side moved into the
/// text-free gap next to them; `ProcessedPage::quad` is the region actually cut out. Each Leptonica step that
/// fails is logged and skipped (the previous image is kept), so one bad step never loses the
/// page. `gray` is the rectified, deskewed and dewarped page; `ocr_input` is derived from it
/// photometrically only (background normalization, optional Sauvola binarization), so both
/// always have identical dimensions and geometry and OCR boxes in `ocr_input` coordinates overlay `gray`.
///
/// `estimated_ppi` assumes the region is a whole page [`ProcessConfig::page_height_inches`]
/// tall, so it is wrong for partial shots; `bocr_ocr` measures the text size itself and
/// uses it only as a fallback.
///
/// # Errors
///
/// * [`VisionError::InvalidRegion`] if a region's quad is degenerate (near-zero size)
pub fn process_still(
    still: &GrayImage,
    regions: &[(PageSide, Quad)],
    config: &ProcessConfig,
) -> Result<Vec<ProcessedPage>, VisionError> {
    // Text clipping and cut letters are judged at analysis resolution, like the live
    // analyzer does.
    let small = downscale(still, AnalyzerConfig::default().analysis_width);
    let regions: Vec<(PageSide, Quad)> = if regions.is_empty() {
        detect_pages(still).regions
    } else {
        // Regions chosen on a preview may cut the first or last letters of the lines at the
        // gutter: such sides are moved out into the gap.
        regions
            .iter()
            .map(|(side, quad)| {
                (
                    *side,
                    normalize(&uncut(&small, &to_pixels(quad, &small)), &small),
                )
            })
            .collect()
    };
    regions
        .iter()
        .map(|(side, quad)| process_region(still, &small, *side, quad, config))
        .collect()
}

fn process_region(
    still: &GrayImage,
    small: &GrayImage,
    side: PageSide,
    quad: &Quad,
    config: &ProcessConfig,
) -> Result<ProcessedPage, VisionError> {
    let corners = to_pixels(quad, still);
    let (qw, qh) = quad_size(&corners);
    if qw < 16.0 || qh < 16.0 {
        return Err(VisionError::InvalidRegion(format!(
            "{side:?} quad is {qw:.0}x{qh:.0} px"
        )));
    }
    let scale = (config.max_page_height as f32 / qh).min(1.0);
    let (out_w, out_h) = (
        (qw * scale).round().max(1.0) as usize,
        (qh * scale).round().max(1.0) as usize,
    );
    let rectified = warp_quad(still, &corners, out_w, out_h);

    let (gray, skew_degrees) = if config.deskew {
        match leptonica::deskew(&to_lept(&rectified)) {
            Ok(deskewed) => (from_lept(deskewed.image), deskewed.angle_degrees),
            Err(error) => {
                log::warn!("vision.process.deskew_failed side={side:?} error={error}");
                (rectified, 0.0)
            }
        }
    } else {
        (rectified, 0.0)
    };

    // Geometry (rectify, deskew, dewarp) is applied to the grayscale page so `gray` and
    // `ocr_input` share one coordinate system; OCR boxes can be drawn over `gray`.
    let mut dewarped = false;
    let gray = if config.dewarp {
        match leptonica::dewarp(&to_lept(&gray)) {
            Ok(Some(image)) if image.width == gray.width && image.height == gray.height => {
                dewarped = true;
                from_lept(image)
            }
            Ok(Some(image)) => {
                log::warn!(
                    "vision.process.dewarp_size_changed side={side:?} from={}x{} to={}x{}",
                    gray.width,
                    gray.height,
                    image.width,
                    image.height
                );
                gray
            }
            Ok(None) => {
                log::debug!("vision.process.dewarp_no_model side={side:?}");
                gray
            }
            Err(error) => {
                log::warn!("vision.process.dewarp_failed side={side:?} error={error}");
                gray
            }
        }
    } else {
        gray
    };

    let mut ocr = to_lept(&gray);
    if config.background_normalize {
        ocr = step(
            ocr,
            "background_normalize",
            side,
            leptonica::background_normalize,
        );
    }
    if config.binarize {
        let half = if config.sauvola_window_half_size == 0 {
            (gray.height / 120).clamp(8, 32)
        } else {
            config.sauvola_window_half_size
        };
        ocr = step(ocr, "sauvola_binarize", side, |image| {
            leptonica::sauvola_binarize(image, half, config.sauvola_factor)
        });
    }

    let (occluded, occlusion) = occluded_rects(&gray);
    let mut metrics = page_metrics(&gray, config.metrics_max_height);
    metrics.occlusion = occlusion;
    metrics.clipped = text_clipped(small, &to_pixels(quad, small), config.clip_margin);
    let estimated_ppi = (gray.height as f32 / config.page_height_inches.max(0.1)).round() as u32;
    Ok(ProcessedPage {
        side,
        quad: *quad,
        gray,
        ocr_input: from_lept(ocr),
        skew_degrees,
        dewarped,
        estimated_ppi,
        metrics,
        occluded,
    })
}

/// Runs one photometric Leptonica step, keeping the input when it fails or changes the size.
fn step(
    image: leptonica::GrayImage,
    name: &str,
    side: PageSide,
    op: impl FnOnce(&leptonica::GrayImage) -> bcode_tesseract_ocr::Result<leptonica::GrayImage>,
) -> leptonica::GrayImage {
    match op(&image) {
        Ok(out) if out.width == image.width && out.height == image.height => out,
        Ok(out) => {
            log::warn!(
                "vision.process.step_size_changed step={name} side={side:?} to={}x{}",
                out.width,
                out.height
            );
            image
        }
        Err(error) => {
            log::warn!("vision.process.step_failed step={name} side={side:?} error={error}");
            image
        }
    }
}

/// Occluder boxes on `gray` and the fraction of the text block they hide, found on a copy
/// [`OCCLUSION_WIDTH`] wide and scaled back.
fn occluded_rects(gray: &GrayImage) -> (Vec<PixelRect>, f32) {
    let small = downscale(gray, OCCLUSION_WIDTH);
    let (sx, sy) = (
        gray.width as f32 / small.width.max(1) as f32,
        gray.height as f32 / small.height.max(1) as f32,
    );
    let occluders = find_occluders(&small);
    log::debug!(
        "vision.process.occluders boxes={} fraction={:.3}",
        occluders.boxes.len(),
        occluders.fraction
    );
    let rects = occluders
        .boxes
        .iter()
        .map(|&(left, top, right, bottom)| PixelRect {
            left: ((left as f32 * sx).floor() as u32).min(gray.width),
            top: ((top as f32 * sy).floor() as u32).min(gray.height),
            right: ((right as f32 * sx).ceil() as u32).min(gray.width),
            bottom: ((bottom as f32 * sy).ceil() as u32).min(gray.height),
        })
        .collect();
    (rects, occluders.fraction)
}

/// Region metrics on a copy at most `max_height` tall; text height scaled back to `gray` px.
fn page_metrics(gray: &GrayImage, max_height: u32) -> FrameMetrics {
    // Occlusion is measured by the caller (on its own copy, with the boxes).
    if max_height == 0 || gray.height <= max_height {
        return analyze_region(gray, false).metrics;
    }
    let width = (u64::from(gray.width) * u64::from(max_height) / u64::from(gray.height)) as u32;
    let small = downscale(gray, width.max(1));
    let mut metrics = analyze_region(&small, false).metrics;
    metrics.text_height_px *= gray.height as f32 / small.height.max(1) as f32;
    metrics
}

fn to_lept(image: &GrayImage) -> leptonica::GrayImage {
    leptonica::GrayImage::new(image.width, image.height, image.data.clone())
}

fn from_lept(image: leptonica::GrayImage) -> GrayImage {
    GrayImage::new(image.width, image.height, image.data)
}
