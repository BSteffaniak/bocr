//! Background processing of captured stills: cut out and clean pages, run
//! the fast margin pass (instant feedback), persist, then full OCR.
//!
//! Stages are traits so the pipeline is testable without Tesseract and
//! storage. Queues are bounded: when OCR falls behind, `submit` reports
//! [`PipelineError::Busy`] instead of growing memory without limit.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use bocr_ocr_models::{PageReading, QuickReading};
use bocr_vision_models::{FrameMetrics, GrayImage, PageSide, PixelRect, ProcessedPage, Quad};

/// Observation id assigned by the sink.
pub type ObservationId = i64;

/// Cuts pages out of a still and prepares them for OCR.
pub trait PageProcessor: Send + Sync {
    /// Processes the regions of one still.
    ///
    /// # Errors
    ///
    /// * the still cannot be processed
    fn process(
        &self,
        still: &GrayImage,
        regions: &[(PageSide, Quad)],
    ) -> Result<Vec<ProcessedPage>, String>;
}

/// Runs OCR.
pub trait PageReader: Send + Sync {
    /// Fast margin pass (page number, running header).
    ///
    /// # Errors
    ///
    /// * OCR fails
    fn quick(&self, page: &GrayImage, ppi: u32) -> Result<QuickReading, String>;

    /// Full-page OCR. `occluded` lists areas of the page hidden by a hand or
    /// fingers, as in [`ProcessedPage::occluded`].
    ///
    /// # Errors
    ///
    /// * OCR fails
    fn full(
        &self,
        page: &GrayImage,
        ppi: u32,
        metrics: &FrameMetrics,
        occluded: &[PixelRect],
    ) -> Result<PageReading, String>;

    /// How many full reads can run concurrently.
    fn workers(&self) -> usize;
}

/// Receives pipeline results (persistence + UI events).
pub trait PageSink: Send + Sync {
    /// A page was cut out and its margins read; persist it.
    ///
    /// # Errors
    ///
    /// * persisting fails (the page is then dropped and reported via `failed`)
    fn captured(
        &self,
        trigger_id: u64,
        page: &ProcessedPage,
        quick: Option<&QuickReading>,
    ) -> Result<ObservationId, String>;

    /// Full OCR of a persisted page finished (`timings`: where its time went).
    fn read(
        &self,
        trigger_id: u64,
        observation: ObservationId,
        page: &ProcessedPage,
        reading: PageReading,
        timings: &StageTimings,
    );

    /// Something failed for a still (side = `None`: the whole still).
    fn failed(&self, trigger_id: u64, side: Option<PageSide>, message: String);

    /// All pages of a still were captured (quick stage done); full OCR may continue.
    fn still_captured(&self, trigger_id: u64);
}

/// A full-resolution still to process.
#[derive(Clone, Debug)]
pub struct StillJob {
    /// Trigger id the still answers.
    pub trigger_id: u64,
    /// Upright full-resolution luma image.
    pub still: GrayImage,
    /// Regions to cut out (normalized).
    pub regions: Vec<(PageSide, Quad)>,
}

/// Pipeline sizing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineConfig {
    /// Stills waiting to be processed.
    pub max_queued_stills: usize,
    /// Pages waiting for full OCR (beyond those being read).
    pub max_queued_pages: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            max_queued_stills: 2,
            max_queued_pages: 8,
        }
    }
}

/// Errors submitting work.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PipelineError {
    /// Too much work queued; try again later.
    #[error("capture pipeline is busy")]
    Busy,
    /// The pipeline was shut down.
    #[error("capture pipeline is closed")]
    Closed,
}

struct PageJob {
    trigger_id: u64,
    observation: ObservationId,
    page: ProcessedPage,
    timings: StageTimings,
    queued_at: Instant,
}

/// Where one page's time went, from still to full reading (milliseconds).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTimings {
    /// Cutting the pages out of the still (whole still).
    pub vision_ms: u64,
    /// The fast margin pass for this page.
    pub quick_ms: u64,
    /// Waiting for a free full-OCR worker.
    pub queued_ms: u64,
    /// Full OCR of this page.
    pub full_ms: u64,
}

fn elapsed_ms(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Running pipeline. Dropping it (or [`Pipeline::close`]) stops intake; queued
/// work still completes on the background threads.
pub struct Pipeline {
    stills: Mutex<Option<SyncSender<StillJob>>>,
    pending: Arc<AtomicUsize>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl std::fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pipeline")
            .field("pending", &self.pending())
            .finish_non_exhaustive()
    }
}

/// Decrements the pending counter when a unit of work ends, on every path.
struct PendingGuard(Arc<AtomicUsize>);

impl Drop for PendingGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Pipeline {
    /// Starts the stage threads.
    ///
    /// # Panics
    ///
    /// * if the operating system refuses to spawn a thread
    #[must_use]
    pub fn start(
        processor: &Arc<dyn PageProcessor>,
        reader: &Arc<dyn PageReader>,
        sink: &Arc<dyn PageSink>,
        config: &PipelineConfig,
    ) -> Self {
        let (still_tx, still_rx) = mpsc::sync_channel::<StillJob>(config.max_queued_stills.max(1));
        let (page_tx, page_rx) = mpsc::sync_channel::<PageJob>(config.max_queued_pages.max(1));
        let pending = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::new();
        // Keep the stages on the fast cores: on a phone's small cores OCR
        // takes several times as long.
        let cores = Arc::new(crate::cores::performance_cores());
        log::info!("capture.pipeline fast_cores={cores:?}");

        {
            let (processor, reader, sink, pending, cores) = (
                processor.clone(),
                reader.clone(),
                sink.clone(),
                pending.clone(),
                cores.clone(),
            );
            threads.push(
                std::thread::Builder::new()
                    .name("bocr-still".to_string())
                    .spawn(move || {
                        let _ = crate::cores::pin_current_thread(&cores);
                        still_stage(&still_rx, &page_tx, &*processor, &*reader, &*sink, &pending);
                    })
                    .expect("spawn still stage"),
            );
        }
        let page_rx = Arc::new(Mutex::new(page_rx));
        for index in 0..reader.workers().max(1) {
            let (reader, sink, page_rx, pending, cores) = (
                reader.clone(),
                sink.clone(),
                page_rx.clone(),
                pending.clone(),
                cores.clone(),
            );
            threads.push(
                std::thread::Builder::new()
                    .name(format!("bocr-ocr-{index}"))
                    .spawn(move || {
                        let _ = crate::cores::pin_current_thread(&cores);
                        full_stage(&page_rx, &*reader, &*sink, &pending);
                    })
                    .expect("spawn OCR worker"),
            );
        }
        Self {
            stills: Mutex::new(Some(still_tx)),
            pending,
            threads: Mutex::new(threads),
        }
    }

    /// Queues a still.
    ///
    /// # Errors
    ///
    /// * [`PipelineError::Busy`] when the queue is full
    /// * [`PipelineError::Closed`] after [`Pipeline::close`]
    pub fn submit(&self, job: StillJob) -> Result<(), PipelineError> {
        let sender = self
            .stills
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .ok_or(PipelineError::Closed)?;
        self.pending.fetch_add(1, Ordering::SeqCst);
        match sender.try_send(job) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.pending.fetch_sub(1, Ordering::SeqCst);
                Err(match error {
                    TrySendError::Full(_) => PipelineError::Busy,
                    TrySendError::Disconnected(_) => PipelineError::Closed,
                })
            }
        }
    }

    /// Stills and pages not yet fully read.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::SeqCst)
    }

    /// Stops accepting stills; queued work finishes in the background.
    pub fn close(&self) {
        self.stills
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
    }

    /// Closes and waits for all queued work to finish.
    pub fn close_and_wait(&self) {
        self.close();
        let threads =
            std::mem::take(&mut *self.threads.lock().unwrap_or_else(PoisonError::into_inner));
        for thread in threads {
            let _ = thread.join();
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.close();
    }
}

fn still_stage(
    stills: &Receiver<StillJob>,
    pages: &SyncSender<PageJob>,
    processor: &dyn PageProcessor,
    reader: &dyn PageReader,
    sink: &dyn PageSink,
    pending: &Arc<AtomicUsize>,
) {
    while let Ok(job) = stills.recv() {
        let _still = PendingGuard(pending.clone());
        let started = Instant::now();
        let processed = match processor.process(&job.still, &job.regions) {
            Ok(pages) => pages,
            Err(message) => {
                log::warn!("capture.still_failed trigger={} {message}", job.trigger_id);
                sink.failed(job.trigger_id, None, message);
                sink.still_captured(job.trigger_id);
                continue;
            }
        };
        let vision_ms = elapsed_ms(started);
        if processed.is_empty() {
            sink.failed(
                job.trigger_id,
                None,
                "no page found in the still".to_string(),
            );
        }
        for page in processed {
            let quick_started = Instant::now();
            let quick = match reader.quick(&page.ocr_input, page.estimated_ppi) {
                Ok(quick) => Some(quick),
                Err(message) => {
                    log::warn!("capture.quick_failed trigger={} {message}", job.trigger_id);
                    None
                }
            };
            let quick_ms = elapsed_ms(quick_started);
            match sink.captured(job.trigger_id, &page, quick.as_ref()) {
                Ok(observation) => {
                    pending.fetch_add(1, Ordering::SeqCst);
                    let page_job = PageJob {
                        trigger_id: job.trigger_id,
                        observation,
                        page,
                        timings: StageTimings {
                            vision_ms,
                            quick_ms,
                            ..StageTimings::default()
                        },
                        queued_at: Instant::now(),
                    };
                    // Blocks when OCR is behind: natural backpressure on stills.
                    if pages.send(page_job).is_err() {
                        pending.fetch_sub(1, Ordering::SeqCst);
                        return;
                    }
                }
                Err(message) => sink.failed(job.trigger_id, Some(page.side), message),
            }
        }
        sink.still_captured(job.trigger_id);
    }
}

fn full_stage(
    pages: &Mutex<Receiver<PageJob>>,
    reader: &dyn PageReader,
    sink: &dyn PageSink,
    pending: &Arc<AtomicUsize>,
) {
    loop {
        let job = {
            let receiver = pages.lock().unwrap_or_else(PoisonError::into_inner);
            receiver.recv()
        };
        let Ok(job) = job else { return };
        let _page = PendingGuard(pending.clone());
        let mut timings = job.timings;
        timings.queued_ms = elapsed_ms(job.queued_at);
        let started = Instant::now();
        let result = reader.full(
            &job.page.ocr_input,
            job.page.estimated_ppi,
            &job.page.metrics,
            &job.page.occluded,
        );
        timings.full_ms = elapsed_ms(started);
        match result {
            Ok(reading) => sink.read(
                job.trigger_id,
                job.observation,
                &job.page,
                reading,
                &timings,
            ),
            Err(message) => {
                log::warn!(
                    "capture.full_failed observation={} {message}",
                    job.observation
                );
                sink.failed(job.trigger_id, Some(job.page.side), message);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bocr_ocr_models::{PageOcr, PageQuality, QualityGrade};
    use std::sync::Condvar;
    use std::time::Duration;

    struct FakeProcessor {
        fail: bool,
    }

    impl PageProcessor for FakeProcessor {
        fn process(
            &self,
            still: &GrayImage,
            regions: &[(PageSide, Quad)],
        ) -> Result<Vec<ProcessedPage>, String> {
            if self.fail {
                return Err("bad still".to_string());
            }
            Ok(regions
                .iter()
                .map(|(side, quad)| ProcessedPage {
                    side: *side,
                    quad: *quad,
                    gray: still.clone(),
                    ocr_input: still.clone(),
                    skew_degrees: 0.0,
                    dewarped: false,
                    estimated_ppi: 300,
                    metrics: FrameMetrics::default(),
                    occluded: Vec::new(),
                })
                .collect())
        }
    }

    /// Full reads block until released, to observe backpressure.
    struct FakeReader {
        gate: Mutex<bool>,
        opened: Condvar,
    }

    impl FakeReader {
        fn new(open: bool) -> Self {
            Self {
                gate: Mutex::new(open),
                opened: Condvar::new(),
            }
        }

        fn open(&self) {
            *self.gate.lock().unwrap() = true;
            self.opened.notify_all();
        }
    }

    impl PageReader for FakeReader {
        fn quick(&self, _page: &GrayImage, _ppi: u32) -> Result<QuickReading, String> {
            Ok(QuickReading {
                printed_number: None,
                header_text: None,
                confidence: 90.0,
            })
        }

        fn full(
            &self,
            page: &GrayImage,
            _ppi: u32,
            _metrics: &FrameMetrics,
            _occluded: &[PixelRect],
        ) -> Result<PageReading, String> {
            drop(
                self.opened
                    .wait_while(self.gate.lock().unwrap(), |open| !*open)
                    .unwrap(),
            );
            Ok(PageReading {
                ocr: PageOcr {
                    width: page.width,
                    height: page.height,
                    lines: Vec::new(),
                    mean_confidence: 90.0,
                },
                body_lines: Vec::new(),
                header_text: None,
                footer_text: None,
                printed_number: None,
                quality: PageQuality {
                    score: 0.9,
                    grade: QualityGrade::Good,
                    mean_confidence: 90.0,
                    dictionary_ratio: 1.0,
                    word_count: 300,
                    issues: Vec::new(),
                },
                occluded: Vec::new(),
                pipeline_version: 0,
            })
        }

        fn workers(&self) -> usize {
            2
        }
    }

    #[derive(Default)]
    struct RecordingSink {
        events: Mutex<Vec<String>>,
        next_id: AtomicUsize,
    }

    impl RecordingSink {
        fn events(&self) -> Vec<String> {
            self.events.lock().unwrap().clone()
        }

        fn push(&self, event: String) {
            self.events.lock().unwrap().push(event);
        }
    }

    impl PageSink for RecordingSink {
        fn captured(
            &self,
            trigger_id: u64,
            page: &ProcessedPage,
            quick: Option<&QuickReading>,
        ) -> Result<ObservationId, String> {
            let id = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
            self.push(format!(
                "captured {trigger_id} {:?} quick={}",
                page.side,
                quick.is_some()
            ));
            Ok(i64::try_from(id).unwrap())
        }

        fn read(
            &self,
            trigger_id: u64,
            observation: ObservationId,
            _page: &ProcessedPage,
            reading: PageReading,
            _timings: &StageTimings,
        ) {
            self.push(format!(
                "read {trigger_id} {observation} {:?}",
                reading.quality.grade
            ));
        }

        fn failed(&self, trigger_id: u64, side: Option<PageSide>, message: String) {
            self.push(format!("failed {trigger_id} {side:?} {message}"));
        }

        fn still_captured(&self, trigger_id: u64) {
            self.push(format!("still {trigger_id}"));
        }
    }

    fn job(trigger_id: u64) -> StillJob {
        StillJob {
            trigger_id,
            still: GrayImage::filled(8, 8, 200),
            regions: vec![(PageSide::Left, Quad::FULL), (PageSide::Right, Quad::FULL)],
        }
    }

    fn wait_for(sink: &RecordingSink, count: usize) {
        for _ in 0..500 {
            if sink.events().len() >= count {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out; events: {:?}", sink.events());
    }

    #[test]
    fn processes_spread_into_two_observations() {
        let sink = Arc::new(RecordingSink::default());
        let pipeline = Pipeline::start(
            &(Arc::new(FakeProcessor { fail: false }) as Arc<dyn PageProcessor>),
            &(Arc::new(FakeReader::new(true)) as Arc<dyn PageReader>),
            &(sink.clone() as Arc<dyn PageSink>),
            &PipelineConfig::default(),
        );
        pipeline.submit(job(7)).unwrap();
        pipeline.close_and_wait();
        let mut events = sink.events();
        events.sort();
        assert_eq!(
            events,
            vec![
                "captured 7 Left quick=true",
                "captured 7 Right quick=true",
                "read 7 1 Good",
                "read 7 2 Good",
                "still 7",
            ]
        );
        assert_eq!(pipeline.pending(), 0);
    }

    #[test]
    fn reports_busy_when_ocr_falls_behind() {
        let sink = Arc::new(RecordingSink::default());
        let reader = Arc::new(FakeReader::new(false));
        let config = PipelineConfig {
            max_queued_stills: 1,
            max_queued_pages: 1,
        };
        let pipeline = Pipeline::start(
            &(Arc::new(FakeProcessor { fail: false }) as Arc<dyn PageProcessor>),
            &(reader.clone() as Arc<dyn PageReader>),
            &(sink.clone() as Arc<dyn PageSink>),
            &config,
        );
        let mut busy = false;
        for trigger in 1..20 {
            if pipeline.submit(job(trigger)) == Err(PipelineError::Busy) {
                busy = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(busy, "pipeline never reported busy: {:?}", sink.events());
        assert!(pipeline.pending() > 0);
        reader.open();
        pipeline.close_and_wait();
        assert_eq!(pipeline.pending(), 0);
        assert_eq!(pipeline.submit(job(99)), Err(PipelineError::Closed));
    }

    #[test]
    fn processor_failure_is_reported_and_still_released() {
        let sink = Arc::new(RecordingSink::default());
        let pipeline = Pipeline::start(
            &(Arc::new(FakeProcessor { fail: true }) as Arc<dyn PageProcessor>),
            &(Arc::new(FakeReader::new(true)) as Arc<dyn PageReader>),
            &(sink.clone() as Arc<dyn PageSink>),
            &PipelineConfig::default(),
        );
        pipeline.submit(job(3)).unwrap();
        wait_for(&sink, 2);
        assert_eq!(sink.events(), vec!["failed 3 None bad still", "still 3"]);
        pipeline.close_and_wait();
        assert_eq!(pipeline.pending(), 0);
    }
}
