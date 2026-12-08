//! Scan diagnostics: what the camera saw and decided, for tuning capture on
//! real devices.
//!
//! When enabled, each scan session writes to `<dir>/session-<id>/`:
//!
//! * `frames.jsonl`: one line per analyzed preview frame (metrics, hints,
//!   region states, capture requests),
//! * `still-<trigger>.jpg`: every full-resolution still as submitted
//!   (upright, grayscale),
//! * `reading-<trigger>-<side>.json`: what full OCR made of each page.
//!
//! Writing never blocks scanning: stills go to a writer thread through a
//! bounded queue and are dropped (and logged) when it is full; any I/O error
//! disables the recorder for the rest of the session.

use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Mutex, PoisonError};

use bocr_capture::{FrameDecision, RegionState};
use bocr_ocr_models::PageReading;
use bocr_vision_models::{FrameAnalysis, GrayImage, PageSide};
use serde::Serialize;

/// JPEG quality of recorded stills.
const STILL_JPEG_QUALITY: u8 = 90;
/// Stills waiting to be written before new ones are dropped.
const STILL_QUEUE: usize = 2;

#[derive(Serialize)]
struct FrameRecord<'a> {
    analysis: &'a FrameAnalysis,
    steady: bool,
    states: Vec<String>,
    tips: Vec<String>,
    capture: Option<u64>,
}

#[derive(Serialize)]
struct ReadingRecord<'a> {
    trigger_id: u64,
    observation_id: i64,
    side: PageSide,
    body: Vec<String>,
    reading: &'a PageReading,
}

/// Records one scan session (see the module docs).
pub struct Recorder {
    dir: PathBuf,
    frames: Mutex<Option<BufWriter<File>>>,
    stills: Option<SyncSender<(u64, GrayImage)>>,
}

impl std::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder")
            .field("dir", &self.dir)
            .finish_non_exhaustive()
    }
}

impl Recorder {
    /// Starts recording session `session_id` under `root`. Returns `None`
    /// (logged) when the directory cannot be created.
    #[must_use]
    pub fn start(root: &Path, session_id: i64) -> Option<Self> {
        let dir = root.join(format!("session-{session_id}"));
        let frames = std::fs::create_dir_all(&dir)
            .and_then(|()| File::create(dir.join("frames.jsonl")))
            .map_err(|error| log::warn!("diagnostics.start_failed dir={} {error}", dir.display()))
            .ok()?;
        let (sender, receiver) = sync_channel::<(u64, GrayImage)>(STILL_QUEUE);
        let still_dir = dir.clone();
        let spawned = std::thread::Builder::new()
            .name("bocr-diagnostics".into())
            .spawn(move || {
                for (trigger_id, still) in receiver {
                    let path = still_dir.join(format!("still-{trigger_id}.jpg"));
                    let written = bocr_vision::encode_jpeg(&still, STILL_JPEG_QUALITY)
                        .map_err(|error| error.to_string())
                        .and_then(|jpeg| {
                            std::fs::write(&path, jpeg).map_err(|error| error.to_string())
                        });
                    if let Err(error) = written {
                        log::warn!("diagnostics.still_failed path={} {error}", path.display());
                    }
                }
            });
        let stills = spawned
            .map_err(|error| log::warn!("diagnostics.thread_failed {error}"))
            .ok()
            .map(|_| sender);
        log::info!("diagnostics.recording dir={}", dir.display());
        Some(Self {
            dir,
            frames: Mutex::new(Some(BufWriter::new(frames))),
            stills,
        })
    }

    /// Records one analyzed frame and the decision taken.
    pub fn frame(&self, analysis: &FrameAnalysis, decision: &FrameDecision) {
        let record = FrameRecord {
            analysis,
            steady: decision.steady,
            states: decision
                .regions
                .iter()
                .map(|region| state_name(&region.state))
                .collect(),
            tips: decision
                .regions
                .iter()
                .filter_map(|region| region.tip.map(|tip| format!("{tip:?}")))
                .collect(),
            capture: decision.capture.as_ref().map(|request| request.trigger_id),
        };
        let mut frames = self.frames.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(writer) = frames.as_mut() else {
            return;
        };
        let written = serde_json::to_writer(&mut *writer, &record)
            .map_err(std::io::Error::other)
            .and_then(|()| writer.write_all(b"\n"))
            // Flush on captures so a crash keeps the frames that led to one.
            .and_then(|()| {
                if record.capture.is_some() {
                    writer.flush()
                } else {
                    Ok(())
                }
            });
        if let Err(error) = written {
            log::warn!(
                "diagnostics.frames_failed dir={} {error}",
                self.dir.display()
            );
            *frames = None;
        }
    }

    /// Queues a still for writing (dropped when the writer is behind).
    pub fn still(&self, trigger_id: u64, still: &GrayImage) {
        let Some(sender) = &self.stills else {
            return;
        };
        match sender.try_send((trigger_id, still.clone())) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                log::debug!("diagnostics.still_dropped trigger={trigger_id}");
            }
            Err(TrySendError::Disconnected(_)) => {
                log::warn!("diagnostics.still_writer_gone trigger={trigger_id}");
            }
        }
    }

    /// Records what full OCR read from one page of a still.
    pub fn reading(
        &self,
        trigger_id: u64,
        observation_id: i64,
        side: PageSide,
        reading: &PageReading,
    ) {
        let record = ReadingRecord {
            trigger_id,
            observation_id,
            side,
            body: reading.body().map(bocr_ocr_models::OcrLine::text).collect(),
            reading,
        };
        let path = self
            .dir
            .join(format!("reading-{trigger_id}-{side:?}.json").to_lowercase());
        let written = serde_json::to_vec_pretty(&record)
            .map_err(std::io::Error::other)
            .and_then(|json| std::fs::write(&path, json));
        if let Err(error) = written {
            log::warn!("diagnostics.reading_failed path={} {error}", path.display());
        }
    }

    /// Flushes buffered frames.
    pub fn flush(&self) {
        if let Some(writer) = self
            .frames
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
            && let Err(error) = writer.flush()
        {
            log::warn!(
                "diagnostics.flush_failed dir={} {error}",
                self.dir.display()
            );
        }
    }
}

fn state_name(state: &RegionState) -> String {
    match state {
        RegionState::Settling => "settling".into(),
        RegionState::Ready => "ready".into(),
        RegionState::Processing => "processing".into(),
        RegionState::Accepted { label } => format!("accepted:{}", label.as_deref().unwrap_or("?")),
        RegionState::Partial { label } => format!("partial:{}", label.as_deref().unwrap_or("?")),
        RegionState::Rejected(hint) => format!("rejected:{hint:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bocr_capture::{CaptureConfig, CaptureController};

    #[test]
    fn records_frames_and_stills() {
        let root = std::env::temp_dir().join(format!("bocr-diag-{}", std::process::id()));
        let recorder = Recorder::start(&root, 7).expect("recorder");
        let analysis = FrameAnalysis {
            timestamp_ms: 5,
            width: 4,
            height: 4,
            ..FrameAnalysis::default()
        };
        let mut controller = CaptureController::new(CaptureConfig::default());
        controller.request_manual();
        let decision = controller.on_frame(&analysis);
        recorder.frame(&analysis, &decision);
        recorder.still(1, &GrayImage::filled(16, 16, 200));
        recorder.flush();
        drop(recorder);
        let dir = root.join("session-7");
        let frames = std::fs::read_to_string(dir.join("frames.jsonl")).expect("frames");
        assert!(frames.contains("\"capture\":1"), "{frames}");
        // The writer thread finishes once the recorder (sender) is dropped.
        for _ in 0..100 {
            if dir.join("still-1.jpg").exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(dir.join("still-1.jpg").exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
