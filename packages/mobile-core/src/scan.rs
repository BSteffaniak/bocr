//! Live scanning: preview analysis, capture decisions, background processing,
//! persistence and UI events.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bocr_capture::{
    CaptureConfig, CaptureController, PageProcessor, PageReader, PageSink, Pipeline,
    PipelineConfig, PipelineError, RegionFeedback, StillJob,
};
use bocr_library_models::{BookId, NewObservation, ScanSession as SessionRecord};
use bocr_ocr::OcrPool;
use bocr_ocr_models::{PageLabel, PageReading, QualityGrade, QuickReading};
use bocr_ordering_models::ObservationId;
use bocr_vision::{AnalyzerConfig, FrameAnalyzer, ProcessConfig};
use bocr_vision_models::{FrameMetrics, GrayImage, PageSide, ProcessedPage, Quad, Rotation};

use crate::app::{Shared, now_ms};
use crate::diagnostics::Recorder;
use crate::error::{CoreError, Result};
use crate::events::{EventQueue, ScanEvent};
use crate::overview::{self, Coverage};

/// JPEG quality of stored page images.
const JPEG_QUALITY: u8 = 85;
/// Shots kept with images per page (best + runner-up); older images are discarded.
const KEPT_IMAGES_PER_PAGE: usize = 2;

/// Overlay feedback for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameFeedback {
    /// Regions.
    pub regions: Vec<RegionFeedback>,
    /// Take a still with this trigger id, if set.
    pub capture_request: Option<u64>,
    /// Pages waiting for OCR.
    pub pending_ocr: u32,
    /// Two-page spread.
    pub is_spread: bool,
    /// Whether the camera is steady.
    pub steady: bool,
}

struct VisionProcessor;

impl PageProcessor for VisionProcessor {
    fn process(
        &self,
        still: &GrayImage,
        regions: &[(PageSide, Quad)],
    ) -> std::result::Result<Vec<ProcessedPage>, String> {
        bocr_vision::process_still(still, regions, &ProcessConfig::default())
            .map_err(|error| error.to_string())
    }
}

struct OcrReader(Arc<OcrPool>);

impl PageReader for OcrReader {
    fn quick(&self, page: &GrayImage, ppi: u32) -> std::result::Result<QuickReading, String> {
        self.0
            .quick_read(page, ppi)
            .map_err(|error| error.to_string())
    }

    fn full(
        &self,
        page: &GrayImage,
        ppi: u32,
        metrics: &FrameMetrics,
    ) -> std::result::Result<PageReading, String> {
        self.0
            .full_read(page, ppi, metrics)
            .map_err(|error| error.to_string())
    }

    fn workers(&self) -> usize {
        self.0.workers()
    }
}

/// State shared by the session and its pipeline sink.
struct SessionState {
    shared: Arc<Shared>,
    book_id: BookId,
    session: SessionRecord,
    controller: Mutex<CaptureController>,
    events: EventQueue,
    target: Mutex<Option<PageLabel>>,
    /// Regions requested per trigger, consumed by `submit_still`.
    requests: Mutex<BTreeMap<u64, Vec<(PageSide, Quad)>>>,
    /// Diagnostics, when enabled.
    recorder: Option<Recorder>,
}

impl SessionState {
    fn still_id(&self, trigger_id: u64) -> i64 {
        // Unique within the book: sessions are few, triggers per session < 2^24.
        self.session.id * (1 << 24) + i64::try_from(trigger_id).unwrap_or(0)
    }

    fn coverage(&self) -> Option<Coverage> {
        self.shared
            .derived(self.book_id)
            .ok()
            .map(|derived| overview::coverage(&derived.ordered))
    }

    fn check_target(&self, label: Option<PageLabel>) {
        let mut target = self.target.lock().unwrap_or_else(PoisonError::into_inner);
        if let (Some(wanted), Some(found)) = (*target, label)
            && wanted == found
        {
            *target = None;
            drop(target);
            self.events.push(ScanEvent::TargetFound {
                label: found.to_string(),
            });
        }
    }

    /// Keeps images only for the best shots of the page containing `observation`.
    fn prune_images(&self, observation: ObservationId) {
        let Ok(derived) = self.shared.derived(self.book_id) else {
            return;
        };
        let Some(page) = derived.ordered.page_of(observation) else {
            return;
        };
        for id in overview::ranked_shots(&derived, page)
            .into_iter()
            .skip(KEPT_IMAGES_PER_PAGE)
        {
            if derived
                .observations
                .get(&id)
                .is_some_and(|stored| stored.image_path.is_some())
                && let Err(error) = self.shared.block_on(self.shared.library.discard_image(id))
            {
                log::warn!("scan.discard_image_failed observation={id} {error}");
            }
        }
    }
}

impl PageSink for SessionState {
    fn captured(
        &self,
        trigger_id: u64,
        page: &ProcessedPage,
        quick: Option<&QuickReading>,
    ) -> std::result::Result<ObservationId, String> {
        let label = quick
            .and_then(|quick| quick.printed_number.as_ref())
            .map(|number| number.label);
        self.events.push(ScanEvent::QuickRead {
            trigger_id,
            side: page.side,
            label: label.map(|label| label.to_string()),
        });
        let image_jpeg = bocr_vision::encode_jpeg(&page.gray, JPEG_QUALITY)
            .map_err(|error| error.to_string())?;
        let stored = self
            .shared
            .block_on(self.shared.library.insert_observation(NewObservation {
                book_id: self.book_id,
                session_id: self.session.id,
                still_id: self.still_id(trigger_id),
                captured_at_ms: now_ms(),
                side: page.side,
                quad: page.quad,
                metrics: page.metrics,
                image_jpeg: Some(image_jpeg),
                quick: quick.cloned(),
            }))
            .map_err(|error| error.to_string())?;
        Ok(stored.id)
    }

    fn read(
        &self,
        trigger_id: u64,
        observation: ObservationId,
        page: &ProcessedPage,
        reading: PageReading,
    ) {
        let grade = reading.quality.grade;
        let issues = reading.quality.issues.clone();
        if let Some(recorder) = &self.recorder {
            recorder.reading(trigger_id, observation, page.side, &reading);
        }
        if let Err(error) = self
            .shared
            .block_on(self.shared.library.set_reading(observation, &reading))
        {
            self.events.push(ScanEvent::CaptureFailed {
                trigger_id,
                message: error.to_string(),
            });
            return;
        }
        self.shared.invalidate(self.book_id);
        let derived = match self.shared.derived(self.book_id) {
            Ok(derived) => derived,
            Err(error) => {
                self.events.push(ScanEvent::CaptureFailed {
                    trigger_id,
                    message: error.to_string(),
                });
                return;
            }
        };
        let slot = derived.ordered.page_of(observation);
        let label = slot
            .and_then(|slot| slot.label)
            .or_else(|| reading.printed_number.as_ref().map(|number| number.label));
        let duplicate = slot.is_some_and(|slot| slot.members.len() > 1);
        let improved = duplicate && slot.is_some_and(|slot| slot.best == observation);
        // Judged on the page with all its shots so far: one partial shot is
        // fine when others cover the rest.
        let page_grade = slot.map_or(grade, |slot| slot.grade);
        let completeness = slot.and_then(|slot| overview::page_completeness(&derived, slot));
        let complete = page_grade != QualityGrade::Poor
            && completeness.is_none_or(|value| value >= overview::COMPLETE_PAGE);
        self.controller
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .region_done(
                trigger_id,
                page.side,
                label.map(|l| l.to_string()),
                page_grade,
                complete,
            );
        self.events.push(ScanEvent::PageAccepted {
            observation_id: observation,
            label: label.map(|label| label.to_string()),
            grade,
            improved,
            duplicate,
            complete,
            completeness_percent: completeness.map(percent),
        });
        if page_grade == QualityGrade::Poor && slot.is_some_and(|slot| slot.members.len() >= 3) {
            self.events.push(ScanEvent::PageNeedsAttention {
                observation_id: observation,
                label: label.map(|label| label.to_string()),
                reasons: issues
                    .into_iter()
                    .map(|issue| overview::quality_note(issue).to_string())
                    .collect(),
            });
        }
        self.check_target(label);
        self.events
            .push(ScanEvent::CoverageChanged(overview::coverage(
                &derived.ordered,
            )));
        self.prune_images(observation);
    }

    fn failed(&self, trigger_id: u64, side: Option<PageSide>, message: String) {
        log::warn!("scan.failed trigger={trigger_id} side={side:?} {message}");
        self.events.push(ScanEvent::CaptureFailed {
            trigger_id,
            message,
        });
    }

    fn still_captured(&self, trigger_id: u64) {
        self.controller
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .still_done(trigger_id);
    }
}

/// A live scanning session for one book.
pub struct ScanSession {
    state: Arc<SessionState>,
    analyzer: Mutex<FrameAnalyzer>,
    pipeline: Pipeline,
}

impl std::fmt::Debug for ScanSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanSession")
            .field("book_id", &self.state.book_id)
            .field("session_id", &self.state.session.id)
            .finish_non_exhaustive()
    }
}

impl ScanSession {
    pub(crate) fn start(shared: Arc<Shared>, book_id: BookId) -> Result<Self> {
        shared.block_on(shared.library.book(book_id))?;
        let ocr = shared.ocr()?;
        let session = shared.block_on(shared.library.start_session(book_id, now_ms()))?;
        let shared_diagnostics = shared
            .diagnostics_dir()
            .and_then(|dir| Recorder::start(&dir, session.id));
        // Analysis fingerprints are view-specific, so pages from earlier
        // sessions are not pre-taught; they are recognized after OCR.
        let controller = CaptureController::new(CaptureConfig::default());
        let state = Arc::new(SessionState {
            shared,
            book_id,
            session,
            controller: Mutex::new(controller),
            events: EventQueue::default(),
            target: Mutex::new(None),
            requests: Mutex::new(BTreeMap::new()),
            recorder: shared_diagnostics,
        });
        let workers = ocr.workers();
        let pipeline = Pipeline::start(
            &(Arc::new(VisionProcessor) as Arc<dyn PageProcessor>),
            &(Arc::new(OcrReader(ocr)) as Arc<dyn PageReader>),
            &(state.clone() as Arc<dyn PageSink>),
            &PipelineConfig {
                max_queued_stills: 2,
                max_queued_pages: workers * 2 + 2,
            },
        );
        if let Some(coverage) = state.coverage() {
            state.events.push(ScanEvent::CoverageChanged(coverage));
        }
        Ok(Self {
            state,
            analyzer: Mutex::new(FrameAnalyzer::new(AnalyzerConfig::default())),
            pipeline,
        })
    }

    /// Session id.
    #[must_use]
    pub fn id(&self) -> i64 {
        self.state.session.id
    }

    /// Analyzes a preview frame (luma plane with row stride).
    ///
    /// # Errors
    ///
    /// * the buffer is smaller than the dimensions require
    pub fn analyze_frame(
        &self,
        luma: &[u8],
        width: u32,
        height: u32,
        row_stride: u32,
        rotation_degrees: i32,
        timestamp_ms: u64,
    ) -> Result<FrameFeedback> {
        // Full-resolution preview: the analyzer downsamples for outlines but
        // measures text height on a full-resolution patch.
        let frame = to_gray(luma, width, height, row_stride)?;
        let frame = bocr_vision::rotate(&frame, Rotation::from_degrees(rotation_degrees));
        let analysis = self
            .analyzer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .analyze(&frame, timestamp_ms);
        let decision = self
            .state
            .controller
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .on_frame(&analysis);
        if let Some(recorder) = &self.state.recorder {
            recorder.frame(&analysis, &decision);
        }
        if let Some(request) = &decision.capture {
            self.state
                .requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(request.trigger_id, request.regions.clone());
        }
        Ok(FrameFeedback {
            regions: decision.regions,
            capture_request: decision.capture.map(|request| request.trigger_id),
            pending_ocr: u32::try_from(self.pipeline.pending()).unwrap_or(u32::MAX),
            is_spread: decision.is_spread,
            steady: decision.steady,
        })
    }

    /// Submits a still (luma plane with row stride) for a trigger.
    ///
    /// # Errors
    ///
    /// * the buffer is too small, or the pipeline is busy or closed
    pub fn submit_still(
        &self,
        trigger_id: u64,
        luma: &[u8],
        width: u32,
        height: u32,
        row_stride: u32,
        rotation_degrees: i32,
    ) -> Result<()> {
        let still = to_gray(luma, width, height, row_stride)?;
        self.submit(trigger_id, &still, rotation_degrees)
    }

    /// Submits a still as JPEG bytes.
    ///
    /// # Errors
    ///
    /// * the JPEG cannot be decoded, or the pipeline is busy or closed
    pub fn submit_still_jpeg(
        &self,
        trigger_id: u64,
        jpeg: &[u8],
        rotation_degrees: i32,
    ) -> Result<()> {
        let still = bocr_vision::decode_image(jpeg)?;
        self.submit(trigger_id, &still, rotation_degrees)
    }

    fn submit(&self, trigger_id: u64, still: &GrayImage, rotation_degrees: i32) -> Result<()> {
        let still = bocr_vision::rotate(still, Rotation::from_degrees(rotation_degrees));
        if let Some(recorder) = &self.state.recorder {
            recorder.still(trigger_id, &still);
        }
        let regions = self
            .state
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&trigger_id)
            .unwrap_or_default();
        match self.pipeline.submit(StillJob {
            trigger_id,
            still,
            regions,
        }) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.state
                    .controller
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .still_done(trigger_id);
                let message = match error {
                    PipelineError::Busy => "still processing earlier pages — slow down a little",
                    PipelineError::Closed => "the scan session has ended",
                };
                self.state.events.push(ScanEvent::CaptureFailed {
                    trigger_id,
                    message: message.to_string(),
                });
                Err(CoreError::Session(message.to_string()))
            }
        }
    }

    /// Captures on the next frame regardless of stability.
    pub fn request_capture(&self) {
        self.state
            .controller
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .request_manual();
    }

    /// Looks for a specific page.
    pub fn set_target(&self, label: Option<PageLabel>) {
        *self
            .state
            .target
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = label;
    }

    /// Waits for and drains events.
    #[must_use]
    pub fn poll_events(&self, timeout: Duration) -> Vec<ScanEvent> {
        self.state.events.poll(timeout)
    }

    /// Current coverage.
    #[must_use]
    pub fn coverage(&self) -> Coverage {
        self.state.coverage().unwrap_or_default()
    }

    /// Ends the session; queued OCR finishes in the background.
    pub fn finish(&self) {
        self.pipeline.close();
        if let Some(recorder) = &self.state.recorder {
            recorder.flush();
        }
        let state = &self.state;
        if let Err(error) = state
            .shared
            .block_on(state.shared.library.end_session(state.session.id, now_ms()))
        {
            log::warn!("scan.end_session_failed {error}");
        }
    }

    /// Ends the session and waits for queued OCR (tests, CLI).
    pub fn finish_and_wait(&self) {
        self.finish();
        self.pipeline.close_and_wait();
    }
}

/// A 0-1 fraction as a whole percentage.
fn percent(fraction: f32) -> u8 {
    // Clamped to 0-100 first, so the cast cannot truncate or wrap.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let value = (fraction.clamp(0.0, 1.0) * 100.0).round() as u8;
    value
}

fn to_gray(luma: &[u8], width: u32, height: u32, row_stride: u32) -> Result<GrayImage> {
    let needed = (row_stride as usize) * (height.saturating_sub(1) as usize) + width as usize;
    if width == 0 || height == 0 || row_stride < width || luma.len() < needed {
        return Err(CoreError::InvalidArgument(format!(
            "luma buffer of {} bytes does not hold {width}x{height} with stride {row_stride}",
            luma.len()
        )));
    }
    Ok(GrayImage::from_strided(width, height, row_stride, luma))
}
