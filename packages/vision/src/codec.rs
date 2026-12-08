//! Grayscale image encoding and decoding.

use bocr_vision_models::GrayImage;
use image::ExtendedColorType;
use image::codecs::jpeg::JpegEncoder;

use crate::VisionError;

/// Encodes a grayscale JPEG (`quality` 1-100, clamped).
///
/// # Errors
///
/// * [`VisionError::Encode`] if the encoder rejects the image (e.g. zero or oversized
///   dimensions)
pub fn encode_jpeg(image: &GrayImage, quality: u8) -> Result<Vec<u8>, VisionError> {
    let mut out = Vec::new();
    JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 100))
        .encode(
            &image.data,
            image.width,
            image.height,
            ExtendedColorType::L8,
        )
        .map_err(VisionError::Encode)?;
    Ok(out)
}

/// Decodes any image format supported by the build (JPEG, PNG) to luminance.
///
/// # Errors
///
/// * [`VisionError::Decode`] if the bytes are not a supported, valid image
pub fn decode_image(bytes: &[u8]) -> Result<GrayImage, VisionError> {
    let luma = image::load_from_memory(bytes)
        .map_err(VisionError::Decode)?
        .into_luma8();
    let (width, height) = luma.dimensions();
    Ok(GrayImage::new(width, height, luma.into_raw()))
}
