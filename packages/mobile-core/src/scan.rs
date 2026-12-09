//! Live scanning: preview analysis, capture decisions, background processing,
//! persistence and UI events.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bocr_capture::{
    CaptureConfig, CaptureController, PageOutcome, PageProcessor, PageReader, PageSink, Pipeline,
    PipelineConfig, PipelineError, RegionFeedback, StageTimings, StillJob,
};
use bocr_library_models::{BookId, NewObservation, ScanSession as SessionRecord};
use bocr_ocr::OcrPool;
use bocr_ocr_models::{PageLabel, PageReading, QuickReading};
use bocr_ordering_models::ObservationId;
use bocr_vision::{AnalyzerConfig, FrameAnalyzer, ProcessConfig};
use bocr_vision_models::{
    FrameMetrics, GrayImage, PageSide, PixelRect, ProcessedPage, Quad, Rotation,
};

use crate::app::{Shared, now_ms};
use crate::diagnostics::{PageRecord, Recorder};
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
    /// Automatic capture is paused until reading catches up.
    pub backlogged: bool,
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
        occluded: &[PixelRect],
    ) -> std::result::Result<PageReading, String> {
        let options = bocr_ocr::ReadOptions {
            occluded: occluded.to_vec(),
            ..bocr_ocr::ReadOptions::default()
        };
        let mut reading = self
            .0
            .full_read_with(page, ppi, metrics, &options)
            .map_err(|error| error.to_string())?;
        reading.pipeline_version = PIPELINE_VERSION;
        Ok(reading)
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
    /// How each requested region looked in the preview that triggered it,
    /// to check the still against (see [`appearance`]).
    expected: Mutex<BTreeMap<u64, Vec<Appearance>>>,
    /// Diagnostics, when enabled.
    recorder: Option<Recorder>,
    /// Observations stored by this session: (id, trigger, side).
    stored: Mutex<Vec<(ObservationId, u64, PageSide)>>,
}

impl SessionState {
    /// Queues an event for the UI (and records it).
    fn emit(&self, event: ScanEvent) {
        if let Some(recorder) = &self.recorder {
            recorder.event(&event);
        }
        self.events.push(event);
    }

    /// Re-reads this book's shots that an older pipeline read, from their
    /// stored page images, so their text stops competing with newer shots.
    /// Runs after the session's own OCR, one page at a time, so it never
    /// slows live scanning. Shots without a stored image keep their old
    /// reading (newer shots of the same page outrank it).
    fn reread_stale(&self) {
        let Ok(ocr) = self.shared.ocr() else {
            return;
        };
        let snapshot = match self
            .shared
            .block_on(self.shared.library.snapshot(self.book_id))
        {
            Ok(snapshot) => snapshot,
            Err(error) => {
                log::warn!("scan.reread_snapshot_failed {error}");
                return;
            }
        };
        let mut reread = 0_usize;
        for stored in &snapshot.observations {
            let Some(old) = &stored.reading else {
                continue;
            };
            let Some(path) = stored.image_path.as_deref() else {
                continue;
            };
            if old.pipeline_version >= PIPELINE_VERSION {
                continue;
            }
            let image = match std::fs::read(path)
                .map_err(|error| error.to_string())
                .and_then(|jpeg| bocr_vision::decode_image(&jpeg).map_err(|e| e.to_string()))
            {
                Ok(image) => image,
                Err(error) => {
                    log::warn!("scan.reread_image_failed observation={} {error}", stored.id);
                    continue;
                }
            };
            // The stored image is the rectified page; OCR measures the text
            // size itself, so the page-height estimate is only a fallback.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let ppi = (f64::from(image.height) / 6.9).round() as u32;
            match ocr.full_read_with(
                &image,
                ppi,
                &stored.metrics,
                &bocr_ocr::ReadOptions::default(),
            ) {
                Ok(mut reading) => {
                    reading.pipeline_version = PIPELINE_VERSION;
                    match self
                        .shared
                        .block_on(self.shared.library.set_reading(stored.id, &reading))
                    {
                        Ok(()) => reread += 1,
                        Err(error) => {
                            log::warn!(
                                "scan.reread_store_failed observation={} {error}",
                                stored.id
                            );
                        }
                    }
                }
                Err(error) => log::warn!("scan.reread_failed observation={} {error}", stored.id),
            }
        }
        if reread > 0 {
            log::info!("scan.reread book={} observations={reread}", self.book_id);
            self.shared.invalidate(self.book_id);
        }
    }

    /// Logs where a page's time went and records its reading (diagnostics).
    fn record_reading(
        &self,
        trigger_id: u64,
        observation: ObservationId,
        page: &ProcessedPage,
        reading: &PageReading,
        timings: &StageTimings,
    ) {
        log::info!(
            "scan.timing trigger={trigger_id} side={:?} vision_ms={} quick_ms={} queued_ms={} full_ms={}",
            page.side,
            timings.vision_ms,
            timings.quick_ms,
            timings.queued_ms,
            timings.full_ms
        );
        if let Some(recorder) = &self.recorder {
            recorder.reading(trigger_id, observation, page.side, reading, timings);
        }
    }

    /// Tells the scan screen what this photo got, right after the page is cut
    /// out (about a second, long before full OCR): if a hand covered part of
    /// the page, that part is shaded and the user is told to move the hand
    /// there. Full OCR then replaces it with the page's real coverage.
    fn early_guidance(&self, trigger_id: u64, page: &ProcessedPage, label: Option<PageLabel>) {
        let (w, h) = (page.gray.width.max(1), page.gray.height.max(1));
        #[allow(clippy::cast_precision_loss)] // image sizes are small
        let missing: Vec<Quad> = page
            .occluded
            .iter()
            .map(|rect| {
                rect_quad(&bocr_ordering_models::NormRect {
                    x0: rect.left as f32 / w as f32,
                    y0: rect.top as f32 / h as f32,
                    x1: rect.right as f32 / w as f32,
                    y1: rect.bottom as f32 / h as f32,
                })
            })
            .collect();
        if missing.is_empty() {
            return;
        }
        let where_missing = hidden_side(&missing);
        self.controller
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .region_seen(
                trigger_id,
                page.side,
                &PageOutcome {
                    label: label.map(|label| label.to_string()),
                    complete: false,
                    missing,
                    where_missing,
                },
            );
    }

    /// Writes the session's diagnostics outcome (after all OCR is done).
    fn complete_diagnostics(&self) {
        let Some(recorder) = &self.recorder else {
            return;
        };
        let stored = self
            .stored
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let (pages, book_text) = match self.shared.derived(self.book_id) {
            Ok(derived) => session_pages(&derived, &stored),
            Err(error) => {
                log::warn!("diagnostics.derive_failed {error}");
                (Vec::new(), String::new())
            }
        };
        let summary = serde_json::json!({
            "session_id": self.session.id,
            "book_id": self.book_id,
            "finished_at_ms": now_ms(),
            "observations": stored.len(),
            "pages": pages.len(),
            "pages_done": pages.iter().filter(|page| page.complete).count(),
        });
        recorder.complete(&pages, &book_text, &summary);
    }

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
            self.emit(ScanEvent::TargetFound {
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
        self.emit(ScanEvent::QuickRead {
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
        self.stored
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((stored.id, trigger_id, page.side));
        if let Some(recorder) = &self.recorder {
            recorder.page_images(trigger_id, page);
        }
        self.early_guidance(trigger_id, page, label);
        Ok(stored.id)
    }

    fn read(
        &self,
        trigger_id: u64,
        observation: ObservationId,
        page: &ProcessedPage,
        reading: PageReading,
        timings: &StageTimings,
    ) {
        let grade = reading.quality.grade;
        let issues = reading.quality.issues.clone();
        self.record_reading(trigger_id, observation, page, &reading, timings);
        if let Err(error) = self
            .shared
            .block_on(self.shared.library.set_reading(observation, &reading))
        {
            self.emit(ScanEvent::CaptureFailed {
                trigger_id,
                message: error.to_string(),
            });
            return;
        }
        self.shared.invalidate(self.book_id);
        let derived = match self.shared.derived(self.book_id) {
            Ok(derived) => derived,
            Err(error) => {
                self.emit(ScanEvent::CaptureFailed {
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
        // Lines still unreadable after fusing every shot of the page.
        let coverage = slot.map(|slot| overview::page_coverage(&derived, slot));
        // Lines still unreadable: on a done page, those seen clearly but
        // misread in every shot (another photo will not fix them).
        let unclear_lines = match (&coverage, slot) {
            (Some(coverage), _) if coverage.done => {
                u32::try_from(coverage.unreadable_lines.len()).unwrap_or(u32::MAX)
            }
            (_, Some(slot)) => slot.suspect_lines,
            _ => bocr_ocr::check_text(&reading).suspect_lines,
        };
        let completeness = slot.and_then(|slot| overview::page_completeness(&derived, slot));
        let complete = coverage.as_ref().map_or_else(
            || bocr_ocr::check_text(&reading).is_clean(),
            |coverage| coverage.done,
        );
        // Unread areas are in the page image of the page's latest shot; they
        // only line up with the live view when that is this shot.
        let (missing, where_missing) = coverage
            .as_ref()
            .filter(|coverage| !coverage.done && coverage.reference == observation)
            .map_or_else(
                || (Vec::new(), None),
                |coverage| {
                    (
                        coverage.missing.iter().map(rect_quad).collect(),
                        overview::where_missing_text(&coverage.where_missing),
                    )
                },
            );
        self.controller
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .region_done(
                trigger_id,
                page.side,
                PageOutcome {
                    label: label.map(|l| l.to_string()),
                    complete,
                    missing,
                    where_missing,
                },
            );
        self.emit(ScanEvent::PageAccepted {
            observation_id: observation,
            label: label.map(|label| label.to_string()),
            grade,
            improved,
            duplicate,
            complete,
            completeness_percent: completeness.map(percent),
            unclear_lines,
        });
        // Still unreadable after several shots: tell the user what is wrong.
        if !complete && unclear_lines > 1 && slot.is_some_and(|slot| slot.members.len() >= 3) {
            self.emit(ScanEvent::PageNeedsAttention {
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
        self.emit(ScanEvent::CaptureFailed {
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
    pipeline: Arc<Pipeline>,
    /// Waits for queued OCR after `finish`, then completes the diagnostics.
    finisher: Mutex<Option<std::thread::JoinHandle<()>>>,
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
            expected: Mutex::new(BTreeMap::new()),
            recorder: shared_diagnostics,
            stored: Mutex::new(Vec::new()),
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
            state.emit(ScanEvent::CoverageChanged(coverage));
        }
        Ok(Self {
            state,
            analyzer: Mutex::new(FrameAnalyzer::new(AnalyzerConfig::default())),
            pipeline: Arc::new(pipeline),
            finisher: Mutex::new(None),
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
        let decision = {
            let mut controller = self
                .state
                .controller
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            controller.set_backlog(self.pipeline.pending());
            controller.on_frame(&analysis)
        };
        if let Some(recorder) = &self.state.recorder {
            recorder.frame(&analysis, &decision);
            if let Some(request) = &decision.capture {
                recorder.request(request.trigger_id, &request.regions);
            }
        }
        if let Some(request) = &decision.capture {
            let small = bocr_vision::downscale(&frame, CHECK_WIDTH);
            if let Some(recorder) = &self.state.recorder {
                recorder.preview(request.trigger_id, &small);
            }
            // Manual captures of nothing in particular are not checked.
            if !request.manual {
                self.state
                    .expected
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(
                        request.trigger_id,
                        request
                            .regions
                            .iter()
                            .map(|(_, quad)| appearance(&small, quad))
                            .collect(),
                    );
            }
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
            backlogged: decision.backlogged,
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
        let expected = self
            .state
            .expected
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&trigger_id);
        if let Some(expected) = expected {
            let small = bocr_vision::downscale(&still, CHECK_WIDTH);
            let mismatch = regions
                .iter()
                .zip(&expected)
                .find_map(|((_, quad), preview)| mismatch(*preview, appearance(&small, quad)));
            if let Some(why) = mismatch {
                // The photo does not show what the preview did (the camera had
                // not settled, or the phone moved): drop it and take another.
                log::info!("scan.still_rejected trigger={trigger_id} {why}");
                self.state
                    .controller
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .still_rejected(trigger_id);
                self.state.emit(ScanEvent::StillRetaken {
                    trigger_id,
                    reason: why,
                });
                return Ok(());
            }
        }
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
                self.state.emit(ScanEvent::CaptureFailed {
                    trigger_id,
                    message: message.to_string(),
                });
                Err(CoreError::Session(message.to_string()))
            }
        }
    }

    /// Submits a recorded still (upright JPEG, see [`crate::diagnostics`]) cut
    /// into the recorded `regions` (empty: detect pages on the still), as
    /// [`crate::replay::replay`] does.
    ///
    /// # Errors
    ///
    /// * the JPEG cannot be decoded, or the pipeline is busy or closed
    pub fn submit_recorded(
        &self,
        trigger_id: u64,
        jpeg: &[u8],
        regions: Vec<(PageSide, Quad)>,
    ) -> Result<()> {
        let still = bocr_vision::decode_image(jpeg)?;
        self.state
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(trigger_id, regions);
        self.submit(trigger_id, &still, 0)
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

    /// Ends the session; queued OCR finishes in the background, then the
    /// diagnostics (when enabled) are completed.
    pub fn finish(&self) {
        let mut finisher = self.finisher.lock().unwrap_or_else(PoisonError::into_inner);
        if finisher.is_some() {
            return;
        }
        self.pipeline.close();
        let (pipeline, waiting) = (self.pipeline.clone(), self.state.clone());
        let spawned = std::thread::Builder::new()
            .name("bocr-scan-finish".into())
            .spawn(move || {
                pipeline.close_and_wait();
                waiting.complete_diagnostics();
                waiting.reread_stale();
            });
        match spawned {
            Ok(handle) => *finisher = Some(handle),
            Err(error) => log::warn!("scan.finish_thread_failed {error}"),
        }
        drop(finisher);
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
        let handle = self
            .finisher
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        match handle {
            Some(handle) => {
                let _ = handle.join();
            }
            None => self.pipeline.close_and_wait(),
        }
    }
}

/// Version of the still-processing and OCR pipeline, recorded on every reading.
///
/// Bump it whenever vision or OCR changes what a reading contains: shots read
/// by an older version are re-read from their stored images, or outranked by
/// newer shots of the same page.
pub const PIPELINE_VERSION: u32 = 4;

/// Width at which a still is compared with the preview that triggered it.
const CHECK_WIDTH: u32 = 480;
/// A still whose page brightness differs from the preview's by more than this
/// (0-255) is rejected.
const MAX_BRIGHTNESS_CHANGE: f32 = 45.0;
/// A still whose page shows less than this fraction of the preview's text is
/// rejected (out of focus, or the page left the frame).
const MIN_TEXT_KEPT: f32 = 0.35;
/// Below this preview text density the text comparison is not meaningful.
const MIN_TEXT_TO_CHECK: f32 = 0.08;

/// How a page region looks: mean brightness and text density over the
/// bounding box of its outline, on an image downscaled to [`CHECK_WIDTH`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct Appearance {
    brightness: f32,
    text_density: f32,
}

fn appearance(image: &GrayImage, quad: &Quad) -> Appearance {
    let (w, h) = (image.width, image.height);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let to_px = |value: f32, size: u32| ((value.clamp(0.0, 1.0) * size as f32) as u32).min(size);
    let xs = quad.corners.map(|corner| to_px(corner.x, w));
    let ys = quad.corners.map(|corner| to_px(corner.y, h));
    let (x0, x1) = (
        xs.into_iter().min().unwrap_or(0),
        xs.into_iter().max().unwrap_or(w),
    );
    let (y0, y1) = (
        ys.into_iter().min().unwrap_or(0),
        ys.into_iter().max().unwrap_or(h),
    );
    if x1 <= x0 + 8 || y1 <= y0 + 8 {
        return Appearance {
            brightness: 0.0,
            text_density: 0.0,
        };
    }
    let mut data = Vec::with_capacity(((x1 - x0) * (y1 - y0)) as usize);
    for y in y0..y1 {
        let row = (y * w) as usize;
        data.extend_from_slice(&image.data[row + x0 as usize..row + x1 as usize]);
    }
    let metrics = bocr_vision::region_metrics(&GrayImage::new(x1 - x0, y1 - y0, data));
    Appearance {
        brightness: metrics.brightness,
        text_density: metrics.text_density,
    }
}

/// Why `still` does not show what `preview` did, if it does not.
fn mismatch(preview: Appearance, still: Appearance) -> Option<String> {
    if (preview.brightness - still.brightness).abs() > MAX_BRIGHTNESS_CHANGE {
        return Some(format!(
            "brightness {:.0} in the preview, {:.0} in the photo",
            preview.brightness, still.brightness
        ));
    }
    if preview.text_density >= MIN_TEXT_TO_CHECK
        && still.text_density < preview.text_density * MIN_TEXT_KEPT
    {
        return Some(format!(
            "text density {:.2} in the preview, {:.2} in the photo",
            preview.text_density, still.text_density
        ));
    }
    None
}

/// Every page holding an observation of this session, as fused from all its
/// shots, and the whole book's text (pages in order, labelled).
fn session_pages(
    derived: &overview::Derived,
    stored: &[(ObservationId, u64, PageSide)],
) -> (Vec<PageRecord>, String) {
    let mut pages = Vec::new();
    let mut book = String::new();
    for slot in &derived.ordered.slots {
        let bocr_ordering_models::Slot::Page(page) = slot else {
            continue;
        };
        let label = overview::label_text(page.label);
        let (text, _) = overview::page_text(derived, page);
        let _ = write!(
            book,
            "===== p. {} =====\n{text}\n\n",
            label.as_deref().unwrap_or("?")
        );
        if !page
            .members
            .iter()
            .any(|id| stored.iter().any(|(own, _, _)| own == id))
        {
            continue;
        }
        let (complete, completeness) = overview::page_done(derived, page);
        let coverage = overview::page_coverage(derived, page);
        pages.push(PageRecord {
            unclear: page
                .lines
                .iter()
                .enumerate()
                .flat_map(|(index, line)| {
                    [
                        (line.suspect, "suspect"),
                        (line.cut_start, "cut start"),
                        (line.cut_end, "cut end"),
                    ]
                    .into_iter()
                    .filter(|(flag, _)| *flag)
                    .map(move |(_, why)| (index, why.to_string()))
                })
                .collect(),
            missing: coverage
                .missing
                .iter()
                .map(|rect| (rect.x0, rect.y0, rect.x1, rect.y1))
                .collect(),
            where_missing: overview::where_missing_text(&coverage.where_missing),
            page_key: page.key,
            label,
            grade: format!("{:?}", page.grade),
            completeness,
            complete,
            shots: page
                .members
                .iter()
                .map(|id| {
                    let own = stored.iter().find(|(own, _, _)| own == id);
                    (
                        *id,
                        own.map(|(_, trigger, _)| *trigger),
                        own.map_or_else(String::new, |(_, _, side)| format!("{side:?}")),
                    )
                })
                .collect(),
            lines: page
                .lines
                .iter()
                .map(|line| (line.text.clone(), line.confidence, line.source))
                .collect(),
        });
    }
    (pages, book)
}

/// Where on the page the hidden areas mostly are, in words ("left side").
fn hidden_side(areas: &[Quad]) -> Option<String> {
    let mut weights = [0.0_f32; 4]; // left, right, top, bottom
    for area in areas {
        let [tl, tr, br, _] = area.corners;
        let size = (tr.x - tl.x).max(0.0) * (br.y - tr.y).max(0.0);
        let (cx, cy) = (f32::midpoint(tl.x, tr.x), f32::midpoint(tr.y, br.y));
        let (horizontal, vertical) = (usize::from(cx >= 0.5), 2 + usize::from(cy >= 0.5));
        weights[horizontal] = size.mul_add((cx - 0.5).abs(), weights[horizontal]);
        weights[vertical] = size.mul_add((cy - 0.5).abs(), weights[vertical]);
    }
    let (index, weight) = weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    (*weight > 0.0).then(|| ["left side", "right side", "top", "bottom"][index].to_string())
}

/// A rectangle normalized to a page image as a quad (corners TL, TR, BR, BL).
fn rect_quad(rect: &bocr_ordering_models::NormRect) -> Quad {
    let point = |x: f32, y: f32| bocr_vision_models::Point {
        x: x.clamp(0.0, 1.0),
        y: y.clamp(0.0, 1.0),
    };
    Quad {
        corners: [
            point(rect.x0, rect.y0),
            point(rect.x1, rect.y0),
            point(rect.x1, rect.y1),
            point(rect.x0, rect.y1),
        ],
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks the still-vs-preview test on the user's recorded sessions: the
    /// preview's region metrics at the capture frame against the still.
    #[test]
    #[ignore = "needs local recorded fixtures"]
    fn recorded_stills_match_their_previews_unless_broken() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/recorded/marriage-family-life");
        if !root.exists() {
            return;
        }
        let mut rejected = Vec::new();
        for session in ["session-1", "session-2"] {
            let dir = root.join(session);
            let frames = std::fs::read_to_string(dir.join("frames.jsonl")).expect("frames");
            for line in frames.lines() {
                let frame: serde_json::Value = serde_json::from_str(line).expect("frame");
                let Some(trigger) = frame["capture"].as_u64() else {
                    continue;
                };
                let Ok(jpeg) = std::fs::read(dir.join(format!("still-{trigger}.jpg"))) else {
                    continue;
                };
                let region = &frame["analysis"]["regions"][0];
                let quad: Quad = serde_json::from_value(region["quad"].clone()).expect("quad");
                #[allow(clippy::cast_possible_truncation)] // metrics are small floats
                let preview = Appearance {
                    brightness: region["metrics"]["brightness"].as_f64().unwrap_or(0.0) as f32,
                    text_density: region["metrics"]["text_density"].as_f64().unwrap_or(0.0) as f32,
                };
                let still = bocr_vision::decode_image(&jpeg).expect("decode");
                let seen = appearance(&bocr_vision::downscale(&still, CHECK_WIDTH), &quad);
                let verdict = mismatch(preview, seen);
                eprintln!(
                    "{session} still-{trigger}: preview {preview:?} still {seen:?} -> {verdict:?}"
                );
                if verdict.is_some() {
                    rejected.push(format!("{session}/{trigger}"));
                }
            }
        }
        // session-1/9 is motion-blurred (the phone moved during the
        // autofocus wait), session-2/1 dark and out of focus (taken before
        // the camera settled); the other 18 stills are good.
        assert_eq!(rejected, ["session-1/9", "session-2/1"]);
    }
}
