//! Tesseract engine pool: lazily created, reused engines for the full and quick passes.

use std::path::PathBuf;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use bcode_tesseract_ocr::{
    BoundingBox, DetailedOptions, DetailedPage, ImageView, InitOptions, PageSegMode,
    TesseractEngine,
};
use bocr_ocr_models::{BBox, OcrLine, OcrWord, PageOcr, PageReading, QuickReading};
use bocr_vision_models::{FrameMetrics, GrayImage};

use crate::layout::{SHORT_ROW_WORDS, interpret_with, read_margins, rows};
use crate::straighten::Straightening;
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
                layout_suspect: false,
                cut_end: false,
                cut_start: false,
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

    /// Full-page OCR with the best engine and default [`ReadOptions`], then
    /// [`crate::interpret`]. Blocks while all `workers` engines are busy.
    ///
    /// `ppi` is only a fallback: the page is measured and rescaled to a canonical text size
    /// first (see [`ReadOptions::target_x_height`]), so a wrong resolution estimate (partial
    /// shots, unusual page sizes) does not hurt recognition.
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
        self.full_read_with(page, ppi, metrics, &ReadOptions::default())
    }

    /// [`Self::full_read`] with explicit options.
    ///
    /// # Errors
    ///
    /// * [`OcrError::InvalidImage`] if the image is empty or inconsistent
    /// * [`OcrError::Tesseract`] if engine creation or recognition fails
    pub fn full_read_with(
        &self,
        page: &GrayImage,
        ppi: u32,
        metrics: &FrameMetrics,
        options: &ReadOptions,
    ) -> Result<PageReading, OcrError> {
        self.full_read_timed(page, ppi, metrics, options)
            .map(|(reading, _)| reading)
    }

    /// [`Self::full_read_with`], also returning where the time went.
    ///
    /// # Errors
    ///
    /// * [`OcrError::InvalidImage`] if the image is empty or inconsistent
    /// * [`OcrError::Tesseract`] if engine creation or recognition fails
    pub fn full_read_timed(
        &self,
        page: &GrayImage,
        ppi: u32,
        metrics: &FrameMetrics,
        options: &ReadOptions,
    ) -> Result<(PageReading, ReadTimings), OcrError> {
        let (ocr, mut timings) = self.full_ocr_timed(page, ppi, options)?;
        let started = Instant::now();
        let occluded: Vec<BBox> = options
            .occluded
            .iter()
            .map(|rect| BBox {
                left: i32::try_from(rect.left).unwrap_or(i32::MAX),
                top: i32::try_from(rect.top).unwrap_or(i32::MAX),
                right: i32::try_from(rect.right).unwrap_or(i32::MAX),
                bottom: i32::try_from(rect.bottom).unwrap_or(i32::MAX),
            })
            .collect();
        let reading = interpret_with(ocr, metrics, &occluded);
        timings.interpret = started.elapsed();
        Ok((reading, timings))
    }

    /// Full-page OCR with default [`ReadOptions`], without interpretation.
    ///
    /// # Errors
    ///
    /// * [`OcrError::InvalidImage`] if the image is empty or inconsistent
    /// * [`OcrError::Tesseract`] if engine creation or recognition fails
    pub fn full_ocr(&self, page: &GrayImage, ppi: u32) -> Result<PageOcr, OcrError> {
        self.full_ocr_with(page, ppi, &ReadOptions::default())
    }

    /// Full-page OCR without interpretation. Boxes are in `page` pixels whatever the
    /// internal rescaling.
    ///
    /// # Errors
    ///
    /// * [`OcrError::InvalidImage`] if the image is empty or inconsistent
    /// * [`OcrError::Tesseract`] if engine creation or recognition fails
    pub fn full_ocr_with(
        &self,
        page: &GrayImage,
        ppi: u32,
        options: &ReadOptions,
    ) -> Result<PageOcr, OcrError> {
        self.full_ocr_timed(page, ppi, options).map(|(ocr, _)| ocr)
    }

    fn full_ocr_timed(
        &self,
        page: &GrayImage,
        ppi: u32,
        options: &ReadOptions,
    ) -> Result<(PageOcr, ReadTimings), OcrError> {
        let started = Instant::now();
        image_view(page)?;
        let prepared = prepare(page, ppi, options);
        let image = image_view(prepared.image.as_ref())?;
        let mut timings = ReadTimings {
            prepare: started.elapsed(),
            ..ReadTimings::default()
        };
        let engine = self.full.checkout()?;
        let waited = started.elapsed().saturating_sub(timings.prepare);
        let recognize = |image: ImageView<'_>| -> Result<Vec<OcrLine>, OcrError> {
            Ok(convert_lines(engine.recognize_detailed(
                image,
                &DetailedOptions {
                    page_seg_mode: Some(options.layout.mode()),
                    source_ppi: self::ppi(prepared.ppi),
                    rectangle: None,
                    variables: options.variables.clone(),
                },
            )?))
        };
        let pass = Instant::now();
        let mut lines = recognize(image)?;
        timings.first_pass = pass.elapsed();
        let mut working = std::borrow::Cow::Borrowed(prepared.image.as_ref());
        let mut chain: Vec<Straightening> = Vec::new();
        if options.straighten && crate::straighten::is_fragmented(&lines, prepared.image.width) {
            let pass = Instant::now();
            let straightened = straighten_reading(prepared.image.as_ref(), &lines, &recognize)?;
            if let Some((image, again, fits)) = straightened {
                working = std::borrow::Cow::Owned(image);
                lines = again;
                chain = fits;
            }
            timings.straighten = pass.elapsed();
        }
        let split = if options.split_columns {
            crate::columns::find_split(&lines, working.width, working.height)
        } else {
            None
        };
        if let Some(split) = split {
            let pass = Instant::now();
            if options.reread_columns {
                let mut merged = Vec::new();
                for (keep, left) in [(split.keep_left, true), (split.keep_right, false)] {
                    if keep {
                        let masked = crate::columns::mask(working.as_ref(), &split, left);
                        merged.extend(recognize(image_view(&masked)?)?);
                        timings.column_reads += 1;
                    }
                }
                lines = merged;
            } else {
                lines = crate::columns::partition(lines, &split);
            }
            timings.columns = pass.elapsed();
        }
        timings.straightened = !chain.is_empty();
        drop(engine);
        to_page_pixels(&mut lines, &chain, prepared.scale);
        log::debug!(
            "ocr.full_read lines={} column_reads={} straightened={} x_height={:?} scale={:.2} ppi={} wait_ms={} prepare_ms={} first_ms={} straighten_ms={} columns_ms={} ms={}",
            lines.len(),
            timings.column_reads,
            timings.straightened,
            prepared.x_height,
            prepared.scale,
            prepared.ppi,
            waited.as_millis(),
            timings.prepare.as_millis(),
            timings.first_pass.as_millis(),
            timings.straighten.as_millis(),
            timings.columns.as_millis(),
            started.elapsed().as_millis()
        );
        Ok((
            PageOcr {
                width: page.width,
                height: page.height,
                mean_confidence: mean_word_confidence(&lines),
                lines,
            },
            timings,
        ))
    }
}

/// Maps boxes of the working image to page pixels: back through the straightening fits
/// (last first), then the rescale.
fn to_page_pixels(lines: &mut [OcrLine], chain: &[Straightening], scale: f32) {
    let rescaled = (scale - 1.0).abs() > f32::EPSILON;
    if chain.is_empty() && !rescaled {
        return;
    }
    let map = |bbox: BBox| {
        let page = chain.iter().rev().fold(bbox, |b, fit| fit.to_page(b));
        if rescaled { unscale(page, scale) } else { page }
    };
    for line in lines {
        line.bbox = map(line.bbox);
        for word in &mut line.words {
            word.bbox = map(word.bbox);
        }
    }
}

/// A straightened image, its reading and the fits that produced it (applied in order).
type Straightened = (GrayImage, Vec<OcrLine>, Vec<Straightening>);

/// Straightens the rows of a fragmented reading (`first`, of `original`) and reads again,
/// returning the best straightened reading if it beats `first` (lower
/// [`fragmentation_cost`]).
///
/// Rows traced from the image come first (they need no usable OCR geometry); rows fitted on
/// the first reading when tracing did not help; a flexible refinement fitted on the best
/// straightened reading if that is still [`doubtful`].
///
/// # Errors
///
/// * [`OcrError`] from recognition
fn straighten_reading(
    original: &GrayImage,
    first: &[OcrLine],
    recognize: &dyn Fn(ImageView<'_>) -> Result<Vec<OcrLine>, OcrError>,
) -> Result<Option<Straightened>, OcrError> {
    let mut cost = fragmentation_cost(first);
    let mut best: Option<Straightened> = None;
    let mut attempt = |fits: Vec<Straightening>,
                       base: &GrayImage,
                       best: &mut Option<Straightened>|
     -> Result<(), OcrError> {
        let Some(fit) = fits.last() else {
            return Ok(());
        };
        let flat = crate::straighten::straighten(base, fit);
        let again = recognize(image_view(&flat)?)?;
        let again_cost = fragmentation_cost(&again);
        log::debug!(
            "ocr.straighten traced={} fits={} cost_before={cost} cost_after={again_cost}",
            fit.traced.is_some(),
            fits.len()
        );
        if again_cost < cost {
            cost = again_cost;
            *best = Some((flat, again, fits));
        }
        Ok(())
    };
    if let Some(fit) = crate::straighten::trace_rows(original) {
        attempt(vec![fit], original, &mut best)?;
    }
    if best.is_none()
        && let Some(fit) =
            crate::straighten::fit_slopes(first, original.width, crate::straighten::SIMPLE_TERMS)
    {
        attempt(vec![fit], original, &mut best)?;
    }
    let refinement = best.as_ref().and_then(|(image, lines, fits)| {
        doubtful(lines, image.width)
            .then(|| {
                crate::straighten::fit_slopes(lines, image.width, crate::straighten::ALL_TERMS).map(
                    |fit| {
                        let mut chain = fits.clone();
                        chain.push(fit);
                        (image.clone(), chain)
                    },
                )
            })
            .flatten()
    });
    if let Some((base, fits)) = refinement {
        attempt(fits, &base, &mut best)?;
    }
    Ok(best)
}

/// A reading with more than one suspect line in this many is still doubtful after
/// straightening (another straightening is tried).
const REFINE_SUSPECT_LINES: usize = 8;

/// Whether a reading still looks fragmented or has many suspect lines.
fn doubtful(lines: &[OcrLine], width: u32) -> bool {
    crate::straighten::is_fragmented(lines, width)
        || lines
            .iter()
            .filter(|line| crate::assess::assess_line(line).suspect)
            .count()
            * REFINE_SUSPECT_LINES
            > lines.len()
}

/// How fragmented a reading is: words read twice by overlapping lines, plus suspect lines
/// (lower is better).
fn fragmentation_cost(lines: &[OcrLine]) -> usize {
    let (duplicates, _) = crate::straighten::duplicate_words(lines);
    let suspect = lines
        .iter()
        .filter(|line| crate::assess::assess_line(line).suspect)
        .count();
    duplicates + 2 * suspect
}

/// Where the time of one full read went (engine checkout waits excluded).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadTimings {
    /// Measuring and rescaling the page.
    pub prepare: Duration,
    /// The first Tesseract pass over the whole page.
    pub first_pass: Duration,
    /// Straightening a fragmented reading and reading it again
    /// ([`ReadOptions::straighten`]).
    pub straighten: Duration,
    /// Whether the straightened reading was kept.
    pub straightened: bool,
    /// Re-reading columns after a column gap was found ([`ReadOptions::split_columns`]).
    pub columns: Duration,
    /// Number of column re-reads (0 without a column gap).
    pub column_reads: u32,
    /// Layout interpretation and grading.
    pub interpret: Duration,
}

impl ReadTimings {
    /// Total time of the read.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.prepare + self.first_pass + self.straighten + self.columns + self.interpret
    }
}

/// How [`OcrPool::full_read_with`] prepares a page for Tesseract.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadOptions {
    /// Rescale the page so its measured body x-height is about this many pixels, and derive
    /// the resolution passed to Tesseract from it (`None`: read the image as given, at the
    /// caller's ppi). Default [`TARGET_X_HEIGHT`].
    pub target_x_height: Option<f32>,
    /// Largest rescale factor applied for [`Self::target_x_height`] (default 1: pages are
    /// only shrunk, never enlarged; enlarging small text did not improve recognition in the
    /// evaluation and costs time).
    pub max_scale: f32,
    /// How Tesseract segments the page (default [`PageLayout::SingleColumn`]).
    pub layout: PageLayout,
    /// Areas of the page hidden by a hand or fingers (from still processing), in pixels of
    /// the page image (default none). Words there are dropped, lines they interrupt split
    /// and marked cut (see [`crate::interpret_with`]); recorded on the reading.
    pub occluded: Vec<bocr_vision_models::PixelRect>,
    /// Look for two text columns in the first reading (a strip of the neighbouring page the
    /// spread split missed) and read each column on its own, dropping a narrow cut-off
    /// neighbour strip (default true). Costs one or two extra reads, only when a column gap
    /// is found.
    pub split_columns: bool,
    /// When the first reading is fragmented (a slanted page read in overlapping pieces),
    /// straighten the text rows and read again, keeping the better reading (default true).
    /// Costs one extra read, only for fragmented readings.
    pub straighten: bool,
    /// After a column gap is found, re-read each kept column on its own (`true`), or cut
    /// the first reading's lines at the gap (`false`, no extra Tesseract pass).
    pub reread_columns: bool,
    /// Tesseract variables set for the read (default none).
    pub variables: Vec<(String, String)>,
}

/// Page segmentation for the full read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PageLayout {
    /// Tesseract's automatic layout analysis (may find columns).
    Auto,
    /// One column of text of varying sizes: a book page (a spread is split into pages
    /// before OCR). Curled lines cannot be mistaken for columns.
    #[default]
    SingleColumn,
    /// One uniform block of text.
    SingleBlock,
}

impl PageLayout {
    const fn mode(self) -> PageSegMode {
        match self {
            Self::Auto => PageSegMode::Auto,
            Self::SingleColumn => PageSegMode::SingleColumn,
            Self::SingleBlock => PageSegMode::SingleBlock,
        }
    }
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            target_x_height: Some(TARGET_X_HEIGHT),
            max_scale: 1.0,
            layout: PageLayout::SingleColumn,
            occluded: Vec::new(),
            split_columns: true,
            straighten: true,
            reread_columns: true,
            variables: Vec::new(),
        }
    }
}

impl ReadOptions {
    /// Reads the image as given at the caller's ppi (the behaviour before text-size
    /// normalization; for comparisons).
    #[must_use]
    pub const fn legacy() -> Self {
        Self {
            target_x_height: None,
            max_scale: 1.0,
            layout: PageLayout::Auto,
            occluded: Vec::new(),
            split_columns: false,
            straighten: false,
            reread_columns: true,
            variables: Vec::new(),
        }
    }
}

/// Body x-height (pixels) pages are rescaled to before OCR by default.
pub const TARGET_X_HEIGHT: f32 = 24.0;
/// Rescaling is skipped when the scale factor is within this ratio of 1.
const SCALE_TOLERANCE: f32 = 0.12;
/// Scale factors are clamped to this range.
const MIN_SCALE: f32 = 0.4;
const MAX_SCALE: f32 = 3.0;
/// Typical body-text x-height in inches (10.5 pt type, x-height ~0.48 em), used to turn a
/// measured x-height into a resolution for Tesseract.
const TYPICAL_X_HEIGHT_INCHES: f32 = 10.5 / 72.0 * 0.48;

/// A page ready for Tesseract.
struct Prepared<'a> {
    image: std::borrow::Cow<'a, GrayImage>,
    /// Factor from page pixels to `image` pixels.
    scale: f32,
    ppi: u32,
    x_height: Option<f32>,
}

fn prepare<'a>(page: &'a GrayImage, ppi: u32, options: &ReadOptions) -> Prepared<'a> {
    let unchanged = |x_height| Prepared {
        image: std::borrow::Cow::Borrowed(page),
        scale: 1.0,
        ppi,
        x_height,
    };
    let Some(target) = options.target_x_height.filter(|target| *target > 0.0) else {
        return unchanged(None);
    };
    let Some(x_height) = crate::scale::estimate_x_height(page) else {
        return unchanged(None);
    };
    let scale = (target / x_height).clamp(MIN_SCALE, options.max_scale.clamp(MIN_SCALE, MAX_SCALE));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // positive, small
    let resolution = |x_height: f32| (x_height / TYPICAL_X_HEIGHT_INCHES).round() as u32;
    if (scale - 1.0).abs() <= SCALE_TOLERANCE {
        return Prepared {
            ppi: resolution(x_height),
            ..unchanged(Some(x_height))
        };
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )] // page sizes are far below 2^24
    let (width, height) = (
        (page.width as f32 * scale).round().max(1.0) as u32,
        (page.height as f32 * scale).round().max(1.0) as u32,
    );
    Prepared {
        image: std::borrow::Cow::Owned(crate::scale::resize(page, width, height)),
        scale,
        ppi: resolution(x_height * scale),
        x_height: Some(x_height),
    }
}

/// Maps a box from rescaled to page pixels.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // pixel coordinates
fn unscale(bbox: BBox, scale: f32) -> BBox {
    let map = |value: i32| (value as f32 / scale).round() as i32;
    BBox {
        left: map(bbox.left),
        top: map(bbox.top),
        right: map(bbox.right),
        bottom: map(bbox.bottom),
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
