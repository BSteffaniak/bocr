//! Tesseract engine pool: lazily created, reused engines for the full and quick passes.

use std::path::PathBuf;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use bcode_tesseract_ocr::{
    BoundingBox, DetailedOptions, DetailedPage, ImageView, InitOptions, PageSegMode,
    TesseractEngine,
};
use bocr_ocr_models::{BBox, OcrLine, OcrWord, PageOcr, PageReading, QuickReading};
use bocr_vision_models::{FrameMetrics, GrayImage};

use crate::layout::{SHORT_ROW_WORDS, interpret, read_margins, rows};
use crate::{OcrConfig, OcrError};

/// Fraction of the page height OCR'd at the top and bottom by [`OcrPool::quick_read`].
pub const QUICK_STRIP: f32 = 0.10;
/// Words below this confidence that contain no letters or digits are dropped as noise.
pub const JUNK_CONFIDENCE: f32 = 10.0;
/// Quick-read rows within this many pixels of the strip's inner edge are treated as cut-off
/// body lines.
const STRIP_EDGE_SLACK: i32 = 2;

/// A set of engines for one language, created on demand up to `capacity`.
struct EngineSet {
    language: String,
    datapath: Option<PathBuf>,
    capacity: usize,
    state: Mutex<SetState>,
    available: Condvar,
}

struct SetState {
    idle: Vec<TesseractEngine>,
    created: usize,
}

/// An engine checked out of an [`EngineSet`]; returned on drop.
struct Checkout<'a> {
    set: &'a EngineSet,
    engine: Option<TesseractEngine>,
}

impl std::ops::Deref for Checkout<'_> {
    type Target = TesseractEngine;

    fn deref(&self) -> &TesseractEngine {
        self.engine.as_ref().expect("engine present until drop")
    }
}

impl Drop for Checkout<'_> {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            self.set.lock().idle.push(engine);
            self.set.available.notify_one();
        }
    }
}

impl EngineSet {
    fn new(language: String, datapath: Option<PathBuf>, capacity: usize) -> Self {
        Self {
            language,
            datapath,
            capacity: capacity.max(1),
            state: Mutex::new(SetState {
                idle: Vec::new(),
                created: 0,
            }),
            available: Condvar::new(),
        }
    }

    /// Engines hold no Rust invariants a panic could break, so a poisoned lock is usable.
    fn lock(&self) -> MutexGuard<'_, SetState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn create(&self) -> Result<TesseractEngine, OcrError> {
        let started = Instant::now();
        let engine = TesseractEngine::new()?;
        engine.init(&InitOptions {
            datapath: self.datapath.clone(),
            language: self.language.clone(),
            engine_mode: None,
        })?;
        log::debug!(
            "ocr.engine.init language={} ms={}",
            self.language,
            started.elapsed().as_millis()
        );
        Ok(engine)
    }

    /// Takes an idle engine, creates one if below capacity, or waits for one.
    fn checkout(&self) -> Result<Checkout<'_>, OcrError> {
        let mut state = self.lock();
        loop {
            if let Some(engine) = state.idle.pop() {
                return Ok(Checkout {
                    set: self,
                    engine: Some(engine),
                });
            }
            if state.created < self.capacity {
                state.created += 1;
                drop(state);
                return match self.create() {
                    Ok(engine) => Ok(Checkout {
                        set: self,
                        engine: Some(engine),
                    }),
                    Err(error) => {
                        self.lock().created -= 1;
                        self.available.notify_one();
                        Err(error)
                    }
                };
            }
            state = self
                .available
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Pool of Tesseract engines: `workers` full-pass engines (best model) plus one dedicated
/// fast engine for [`Self::quick_read`], so scan feedback never queues behind full pages.
///
/// Engines are created lazily on first use (initialization costs a few hundred
/// milliseconds) and reused. The pool is `Send + Sync`; share it behind an `Arc`.
pub struct OcrPool {
    full: EngineSet,
    fast: EngineSet,
}

impl std::fmt::Debug for OcrPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OcrPool")
            .field("full_language", &self.full.language)
            .field("fast_language", &self.fast.language)
            .field("workers", &self.full.capacity)
            .finish_non_exhaustive()
    }
}

fn image_view(page: &GrayImage) -> Result<ImageView<'_>, OcrError> {
    let invalid = || OcrError::InvalidImage {
        width: page.width,
        height: page.height,
    };
    let width = i32::try_from(page.width).map_err(|_| invalid())?;
    let height = i32::try_from(page.height).map_err(|_| invalid())?;
    if width == 0 || height == 0 || page.data.len() != page.width as usize * page.height as usize {
        return Err(invalid());
    }
    Ok(ImageView {
        bytes: &page.data,
        width,
        height,
        bytes_per_pixel: 1,
        bytes_per_line: width,
    })
}

const fn bbox(source: BoundingBox) -> BBox {
    BBox {
        left: source.left,
        top: source.top,
        right: source.right,
        bottom: source.bottom,
    }
}

/// Converts Tesseract output, dropping junk words (empty, or low-confidence punctuation
/// noise) and lines left empty.
fn convert_lines(page: DetailedPage) -> Vec<OcrLine> {
    page.lines
        .into_iter()
        .filter_map(|line| {
            let words: Vec<OcrWord> = line
                .words
                .into_iter()
                .filter_map(|word| {
                    let text = word.text.trim().to_string();
                    let junk = text.is_empty()
                        || (word.confidence < JUNK_CONFIDENCE
                            && !text.chars().any(char::is_alphanumeric));
                    (!junk).then(|| OcrWord {
                        text,
                        confidence: word.confidence,
                        bbox: bbox(word.bbox),
                    })
                })
                .collect();
            (!words.is_empty()).then(|| OcrLine {
                words,
                confidence: line.confidence,
                bbox: bbox(line.bbox),
                paragraph: u32::try_from(line.paragraph).unwrap_or(u32::MAX),
                block: u32::try_from(line.block).unwrap_or(u32::MAX),
            })
        })
        .collect()
}

#[allow(clippy::cast_precision_loss)] // word counts are small
fn mean_word_confidence(lines: &[OcrLine]) -> f32 {
    let (sum, count) = lines
        .iter()
        .flat_map(|line| &line.words)
        .fold((0.0, 0_usize), |(sum, count), word| {
            (sum + word.confidence, count + 1)
        });
    if count == 0 { 0.0 } else { sum / count as f32 }
}

fn ppi(value: u32) -> Option<i32> {
    i32::try_from(value).ok().filter(|ppi| *ppi > 0)
}

/// Which margin a quick-read strip covers.
#[derive(Clone, Copy)]
enum Strip {
    Top,
    Bottom,
}

impl OcrPool {
    /// Creates a pool. No engine is created yet (see [`Self::warm_up`]).
    ///
    /// # Errors
    ///
    /// * [`OcrError::Config`] if a language is empty or `tessdata_dir` is set but lacks a
    ///   `<language>.traineddata` file
    pub fn new(config: OcrConfig) -> Result<Self, OcrError> {
        for language in [&config.fast_language, &config.best_language] {
            if language.trim().is_empty() {
                return Err(OcrError::Config("empty OCR language".to_string()));
            }
            if let Some(dir) = &config.tessdata_dir {
                for part in language.split('+') {
                    let file = dir.join(format!("{part}.traineddata"));
                    if !file.is_file() {
                        return Err(OcrError::Config(format!(
                            "missing traineddata {}",
                            file.display()
                        )));
                    }
                }
            }
        }
        Ok(Self {
            full: EngineSet::new(
                config.best_language,
                config.tessdata_dir.clone(),
                config.workers,
            ),
            fast: EngineSet::new(config.fast_language, config.tessdata_dir, 1),
        })
    }

    /// Number of full-pass engines (maximum concurrent [`Self::full_read`] calls).
    #[must_use]
    pub const fn workers(&self) -> usize {
        self.full.capacity
    }

    /// Creates the fast engine and one full engine ahead of time (e.g. when the scan screen
    /// opens) so the first capture does not pay initialization.
    ///
    /// # Errors
    ///
    /// * [`OcrError::Tesseract`] if an engine cannot be created or initialized
    pub fn warm_up(&self) -> Result<(), OcrError> {
        drop(self.fast.checkout()?);
        drop(self.full.checkout()?);
        Ok(())
    }

    /// Fast pass for instant scan feedback: OCRs only the top and bottom
    /// [`QUICK_STRIP`] of the page with the fast engine and returns the page number and
    /// running header.
    ///
    /// Each strip is read in sparse-text mode (finds a lone corner number next to a centred
    /// title); when no number is found the strips are re-read as a single block and the
    /// better reading kept. Only the outermost short row of each strip is used.
    ///
    /// # Errors
    ///
    /// * [`OcrError::InvalidImage`] if the image is empty or inconsistent
    /// * [`OcrError::Tesseract`] if engine creation or recognition fails
    pub fn quick_read(&self, page: &GrayImage, ppi: u32) -> Result<QuickReading, OcrError> {
        let started = Instant::now();
        let image = image_view(page)?;
        let engine = self.fast.checkout()?;
        let mut best = Self::quick_with_mode(&engine, image, page, ppi, PageSegMode::SparseText)?;
        if best.printed_number.is_none() {
            let block = Self::quick_with_mode(&engine, image, page, ppi, PageSegMode::SingleBlock)?;
            let better = block.printed_number.is_some()
                || (best.header_text.is_none() && block.header_text.is_some());
            if better {
                best = block;
            }
        }
        log::debug!(
            "ocr.quick_read number={:?} header={:?} ms={}",
            best.printed_number.as_ref().map(|number| number.label),
            best.header_text,
            started.elapsed().as_millis()
        );
        Ok(best)
    }

    fn quick_with_mode(
        engine: &TesseractEngine,
        image: ImageView<'_>,
        page: &GrayImage,
        ppi: u32,
        mode: PageSegMode,
    ) -> Result<QuickReading, OcrError> {
        let mut header = Vec::new();
        let mut footer = Vec::new();
        for strip in [Strip::Top, Strip::Bottom] {
            let lines = Self::read_strip(engine, image, ppi, mode, strip)?;
            let edge = strip_bounds(image.height, strip);
            let rows = rows(&lines);
            let row = match strip {
                Strip::Top => rows
                    .first()
                    .filter(|row| row.bbox.bottom < edge.bottom - STRIP_EDGE_SLACK),
                Strip::Bottom => rows
                    .last()
                    .filter(|row| row.bbox.top > edge.top + STRIP_EDGE_SLACK),
            };
            if let Some(row) = row {
                let words: Vec<OcrWord> = row.words(&lines).into_iter().cloned().collect();
                if words.len() <= SHORT_ROW_WORDS {
                    match strip {
                        Strip::Top => header.push(words),
                        Strip::Bottom => footer.push(words),
                    }
                }
            }
        }
        let header_refs: Vec<Vec<&OcrWord>> =
            header.iter().map(|row| row.iter().collect()).collect();
        let footer_refs: Vec<Vec<&OcrWord>> =
            footer.iter().map(|row| row.iter().collect()).collect();
        let margins = read_margins(&header_refs, &footer_refs, page.width);
        Ok(QuickReading {
            printed_number: margins.number,
            header_text: margins.header_text,
            confidence: margins.confidence,
        })
    }

    /// OCRs one margin strip. The strip is passed as a sub-slice of the page buffer (rows
    /// are contiguous, so nothing is copied) rather than with `SetRectangle`: with the
    /// bundled Tesseract 5.5.2 LSTM engine, `SetRectangle` on the full page found the right
    /// word boxes but recognized garbage at confidence 0 (likely the recognizer sampling the
    /// uncropped original image).
    fn read_strip(
        engine: &TesseractEngine,
        image: ImageView<'_>,
        ppi: u32,
        mode: PageSegMode,
        strip: Strip,
    ) -> Result<Vec<OcrLine>, OcrError> {
        let bounds = strip_bounds(image.height, strip);
        // Bounds are within 0..=height and the view's buffer was validated.
        let row_bytes = usize::try_from(image.bytes_per_line).unwrap_or(0);
        let (top, bottom) = (
            usize::try_from(bounds.top).unwrap_or(0),
            usize::try_from(bounds.bottom).unwrap_or(0),
        );
        let view = ImageView {
            bytes: &image.bytes[top * row_bytes..bottom * row_bytes],
            height: bounds.height(),
            ..image
        };
        let page = engine.recognize_detailed(
            view,
            &DetailedOptions {
                page_seg_mode: Some(mode),
                source_ppi: self::ppi(ppi),
                rectangle: None,
                variables: Vec::new(),
            },
        )?;
        let mut lines = convert_lines(page);
        let shift = |bbox: &mut BBox| {
            bbox.top += bounds.top;
            bbox.bottom += bounds.top;
        };
        for line in &mut lines {
            shift(&mut line.bbox);
            for word in &mut line.words {
                shift(&mut word.bbox);
            }
        }
        Ok(lines)
    }

    /// Full-page OCR with the best engine (automatic page segmentation), then
    /// [`crate::interpret`]. Blocks while all `workers` engines are busy.
    ///
    /// # Errors
    ///
    /// * [`OcrError::InvalidImage`] if the image is empty or inconsistent
    /// * [`OcrError::Tesseract`] if engine creation or recognition fails
    pub fn full_read(
        &self,
        page: &GrayImage,
        ppi: u32,
        metrics: &FrameMetrics,
    ) -> Result<PageReading, OcrError> {
        let ocr = self.full_ocr(page, ppi)?;
        Ok(interpret(ocr, metrics))
    }

    /// Full-page OCR without interpretation.
    ///
    /// # Errors
    ///
    /// * [`OcrError::InvalidImage`] if the image is empty or inconsistent
    /// * [`OcrError::Tesseract`] if engine creation or recognition fails
    pub fn full_ocr(&self, page: &GrayImage, ppi: u32) -> Result<PageOcr, OcrError> {
        let started = Instant::now();
        let image = image_view(page)?;
        let engine = self.full.checkout()?;
        let waited = started.elapsed();
        let detailed = engine.recognize_detailed(
            image,
            &DetailedOptions {
                page_seg_mode: Some(PageSegMode::Auto),
                source_ppi: self::ppi(ppi),
                rectangle: None,
                variables: Vec::new(),
            },
        )?;
        drop(engine);
        let lines = convert_lines(detailed);
        log::debug!(
            "ocr.full_read lines={} wait_ms={} ms={}",
            lines.len(),
            waited.as_millis(),
            started.elapsed().as_millis()
        );
        Ok(PageOcr {
            width: page.width,
            height: page.height,
            mean_confidence: mean_word_confidence(&lines),
            lines,
        })
    }
}

fn strip_bounds(height: i32, strip: Strip) -> BoundingBox {
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // pixel rows
    let size = ((height as f32 * QUICK_STRIP).round() as i32).clamp(1, height);
    match strip {
        Strip::Top => BoundingBox {
            left: 0,
            top: 0,
            right: 0,
            bottom: size,
        },
        Strip::Bottom => BoundingBox {
            left: 0,
            top: height - size,
            right: 0,
            bottom: height,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_is_send_and_sync() {
        const fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<OcrPool>();
    }

    #[test]
    fn missing_traineddata_is_a_config_error() {
        let config = OcrConfig {
            tessdata_dir: Some(std::env::temp_dir().join("bocr-no-such-tessdata")),
            ..OcrConfig::default()
        };
        assert!(matches!(OcrPool::new(config), Err(OcrError::Config(_))));
    }

    #[test]
    fn empty_image_is_rejected() {
        let pool = OcrPool::new(OcrConfig::default()).unwrap();
        let empty = GrayImage::new(0, 0, Vec::new());
        assert!(matches!(
            pool.quick_read(&empty, 300),
            Err(OcrError::InvalidImage { .. })
        ));
    }
}
