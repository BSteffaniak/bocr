#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Live page detection, quality scoring and page image cleanup for bocr.
//!
//! * [`FrameAnalyzer`] runs on every analysis-stream frame (~1280x720 luminance): it finds the
//!   page outline (or both pages of an open spread), measures sharpness, motion, glare,
//!   clipping, text size, occlusion and text density per page, fingerprints the page content
//!   and derives [`CaptureHint`](bocr_vision_models::CaptureHint)s.
//! * [`process_still`] cuts the pages out of a full-resolution still, rectifies them and
//!   prepares them for OCR with Leptonica.
//!
//! All quads are normalized to the upright frame (see [`bocr_vision_models`]).

mod analyzer;
mod clip;
mod codec;
mod detect;
mod edges;
mod gutter;
mod imaging;
mod metrics;
mod motion;
mod occlusion;
mod process;

pub use analyzer::{AnalyzerConfig, FrameAnalyzer, touches_border};
pub use bocr_vision_models as models;
pub use codec::{decode_image, encode_jpeg};
pub use detect::{PageDetection, check_edges, cut_text_lines, detect_pages, detect_pages_with};
pub use edges::{MARGIN as EDGE_MARGIN, SideCheck};
pub use imaging::{downscale, rotate};
pub use metrics::{GLARE_LEVEL, hamming, region_metrics};
pub use motion::{Shift, estimate_shift};
pub use process::{ProcessConfig, process_still};

/// Errors from image processing and codecs.
#[derive(Debug, thiserror::Error)]
pub enum VisionError {
    /// A Leptonica operation failed.
    #[error("leptonica failed: {0}")]
    Leptonica(#[from] bcode_tesseract_ocr::Error),
    /// Image bytes could not be decoded.
    #[error("failed to decode image: {0}")]
    Decode(#[source] image::ImageError),
    /// An image could not be encoded.
    #[error("failed to encode image: {0}")]
    Encode(#[source] image::ImageError),
    /// A page region is degenerate.
    #[error("invalid page region: {0}")]
    InvalidRegion(String),
}
