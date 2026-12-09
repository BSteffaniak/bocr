//! Scan events delivered to the UI by polling.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use bocr_ocr_models::QualityGrade;
use bocr_vision_models::PageSide;

use crate::overview::Coverage;

/// Something that happened in the background during scanning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanEvent {
    /// The fast margin pass read a region of a still.
    QuickRead {
        /// Still trigger id.
        trigger_id: u64,
        /// Region.
        side: PageSide,
        /// Page label, if read.
        label: Option<String>,
    },
    /// Full OCR finished and the page was stored.
    PageAccepted {
        /// Observation.
        observation_id: i64,
        /// Resolved page label.
        label: Option<String>,
        /// Grade of this shot.
        grade: QualityGrade,
        /// Whether this shot became the page's best shot of several.
        improved: bool,
        /// Whether the page had been captured before.
        duplicate: bool,
        /// Whether the page (all its shots so far) looks complete and well
        /// read, so the user can move on.
        complete: bool,
        /// Estimated share of the page's text captured so far, when known.
        completeness_percent: Option<u8>,
        /// Lines of the page (all its shots fused) that still do not read
        /// reliably; on a complete page, lines seen clearly but misread in
        /// every shot ("may be wrong", listed for review).
        unclear_lines: u32,
    },
    /// A captured page is poor and should be rescanned.
    PageNeedsAttention {
        /// Observation.
        observation_id: i64,
        /// Page label.
        label: Option<String>,
        /// Human-readable reasons.
        reasons: Vec<String>,
    },
    /// A still could not be processed.
    CaptureFailed {
        /// Still trigger id.
        trigger_id: u64,
        /// Details.
        message: String,
    },
    /// A still did not show what the preview did (the camera had not settled
    /// or the phone moved); it was dropped and the view is taken again.
    StillRetaken {
        /// Still trigger id.
        trigger_id: u64,
        /// What differed.
        reason: String,
    },
    /// Coverage changed.
    CoverageChanged(Coverage),
    /// The targeted page was captured.
    TargetFound {
        /// Its label.
        label: String,
    },
}

/// Bounded event queue with blocking poll. Oldest events are dropped when
/// the UI stops polling, except that the newest coverage always survives.
#[derive(Debug, Default)]
pub struct EventQueue {
    events: Mutex<VecDeque<ScanEvent>>,
    ready: Condvar,
}

const MAX_EVENTS: usize = 256;

impl EventQueue {
    /// Adds an event.
    pub fn push(&self, event: ScanEvent) {
        let mut events = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(event, ScanEvent::CoverageChanged(_)) {
            events.retain(|queued| !matches!(queued, ScanEvent::CoverageChanged(_)));
        }
        if events.len() >= MAX_EVENTS {
            events.pop_front();
        }
        events.push_back(event);
        drop(events);
        self.ready.notify_all();
    }

    /// Waits up to `timeout` for events and drains them.
    pub fn poll(&self, timeout: Duration) -> Vec<ScanEvent> {
        let (mut events, _) = self
            .ready
            .wait_timeout_while(
                self.events.lock().unwrap_or_else(PoisonError::into_inner),
                timeout,
                |events| events.is_empty(),
            )
            .unwrap_or_else(PoisonError::into_inner);
        let drained = events.drain(..).collect();
        drop(events);
        drained
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_times_out_empty_and_drains_in_order() {
        let queue = EventQueue::default();
        assert_eq!(queue.poll(Duration::from_millis(1)), Vec::new());
        for trigger_id in 1..=3 {
            queue.push(ScanEvent::CaptureFailed {
                trigger_id,
                message: String::new(),
            });
        }
        let ids: Vec<u64> = queue
            .poll(Duration::from_millis(1))
            .into_iter()
            .map(|event| match event {
                ScanEvent::CaptureFailed { trigger_id, .. } => trigger_id,
                _ => 0,
            })
            .collect();
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn keeps_only_latest_coverage() {
        let queue = EventQueue::default();
        queue.push(ScanEvent::CoverageChanged(Coverage::default()));
        queue.push(ScanEvent::CoverageChanged(Coverage {
            captured: 5,
            ..Coverage::default()
        }));
        let events = queue.poll(Duration::from_millis(1));
        assert_eq!(events.len(), 1);
    }
}
