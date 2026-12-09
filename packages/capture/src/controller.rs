//! The capture decision state machine: from analysis frames to "take a still now".
//!
//! Pure and single-threaded: the caller feeds frames and results; time comes
//! from frame timestamps, so behaviour is deterministic in tests.
//!
//! The rules, in the order a user meets them:
//!
//! * **Steady**: the camera displacement between frames stays within a hand
//!   tremor and the scene does not change, for `settle_ms`. Page detection
//!   (one page or a spread, exact outline) is not part of steadiness, so
//!   detection flicker never restarts the wait.
//! * **Sharpest frame**: once steady, wait for a frame whose sharpness is near
//!   the best seen while steady (autofocus settling), or give up waiting
//!   after a while.
//! * **New view**: capture when nothing was captured yet, or since the last
//!   still the camera moved away (net displacement) or the scene changed (a
//!   page turned). Holding still over a view
//!   whose result was partial or poor re-shoots it a few times.
//! * Only [`CaptureHint::blocks_capture`] hints (motion, darkness) prevent a
//!   capture; the others are shown as tips. Partial, glary or partly covered
//!   shots still add text and are stitched with other shots of the page.

use std::collections::BTreeMap;

use bocr_vision_models::{CaptureHint, FrameAnalysis, PageSide, Point, Quad, RegionAnalysis};

/// Tunables for capture triggering.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureConfig {
    /// The view must stay steady (and capturable) this long before a still is
    /// requested.
    pub settle_ms: u64,
    /// Max camera displacement between consecutive frames (frame pixels) of a
    /// steady frame.
    pub steady_shift_px: f32,
    /// Max scene change between consecutive frames (mean absolute luminance
    /// difference after compensating the displacement, 0-255) of a steady
    /// frame.
    pub steady_change: f32,
    /// Net camera displacement since the last still, as a fraction of the
    /// frame width, at which the view counts as new.
    pub moved_fraction: f32,
    /// Scene change summed over changing frames since the last still at which
    /// the view counts as new (a page turned under a fixed camera).
    pub moved_change: f32,
    /// Min dHash distance of a region from the last captured view at which the
    /// view counts as new even without motion (a page turned under a fixed
    /// camera between frames).
    pub new_view_hamming: u32,
    /// A steady frame is sharp enough once its sharpness reaches this fraction
    /// of the best seen while steady.
    pub peak_fraction: f32,
    /// After steady this long, capture even if the sharpness never peaks again.
    pub max_focus_wait_ms: u64,
    /// Holding still over a view whose result was partial or poor re-shoots it
    /// after this long.
    pub retry_ms: u64,
    /// Re-shoots of one view without moving.
    pub max_retries: u32,
    /// How long a still may stay unanswered before it is considered lost.
    pub still_timeout_ms: u64,
    /// Max stills being processed before new captures are held back.
    pub max_pending_stills: usize,
    /// Min fraction of a region covered by text before it is worth capturing
    /// (blank walls, desks and empty pages are never captured automatically).
    pub min_text_density: f32,
    /// No automatic capture this long after the first frame: the camera's
    /// full-resolution stream is still settling focus and exposure.
    pub warmup_ms: u64,
    /// When the last still of this view left its page partly unread, scene
    /// change (summed, as for `moved_change`) at which the view counts as new:
    /// a hand moved off the unread part.
    pub partial_moved_change: f32,
    /// Pages waiting for full OCR at which no automatic still is taken (the
    /// user is told reading is catching up) instead of piling up stills.
    pub max_backlog: usize,
    /// A burst of scene change (frames of change, merged across pauses
    /// shorter than `burst_gap_ms`) summing to this is a page turn. Measured
    /// on real sessions: a hand moving sums 20-160, a page turn 390-960.
    pub page_turn_change: f32,
    /// A single frame changing this much is a page turn (hands peak at ~22,
    /// turns at 65-110).
    pub page_turn_peak: f32,
    /// Pauses shorter than this join bursts of change.
    pub burst_gap_ms: u64,
    /// Camera displacement within one burst of movement, as a fraction of the
    /// frame width, at which another page is in view. Real sessions: a hand
    /// moving shifts the estimate by up to ~14%; panning across a spread to
    /// the facing page moved it ~29% at once.
    pub pan_fraction: f32,
    /// No text in view this long means the page left the view.
    pub no_text_ms: u64,
    /// A region more covered than this (fraction of its text area hidden) is
    /// never captured automatically: nothing useful is visible. Real
    /// hand-on-page shots were 0.08-0.35; stray shots of the floor or a desk
    /// mistaken for a page were 0.57-0.69.
    pub max_capture_occlusion: f32,
    /// Once the session has captured pages, a region darker than this
    /// fraction of their paper brightness is not a page (the table seen while
    /// turning one: ~0.55 of the paper on real sessions).
    pub min_paper_brightness: f32,
    /// Before any page is known, regions darker than this (0-255) are not
    /// photographed automatically.
    pub min_brightness_unknown: f32,
    /// Before any page is known, regions more covered than this are not
    /// photographed automatically (real first shots: 0.14-0.30; the floor at
    /// the start of a session: 0.42-0.69).
    pub max_occlusion_unknown: f32,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            settle_ms: 350,
            steady_shift_px: 4.0,
            steady_change: 12.0,
            moved_fraction: 0.15,
            moved_change: 40.0,
            new_view_hamming: 20,
            peak_fraction: 0.8,
            max_focus_wait_ms: 1_200,
            retry_ms: 3_000,
            warmup_ms: 1_200,
            partial_moved_change: 15.0,
            max_backlog: 3,
            page_turn_change: 250.0,
            page_turn_peak: 40.0,
            burst_gap_ms: 500,
            pan_fraction: 0.2,
            no_text_ms: 300,
            max_capture_occlusion: 0.5,
            min_paper_brightness: 0.75,
            min_brightness_unknown: 90.0,
            max_occlusion_unknown: 0.35,
            max_retries: 2,
            still_timeout_ms: 8_000,
            max_pending_stills: 2,
            min_text_density: 0.12,
        }
    }
}

/// Overlay state of a region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionState {
    /// Found, waiting to steady (or for text to appear).
    Settling,
    /// Steady; a still is (being) requested.
    Ready,
    /// A still of this view is being processed.
    Processing,
    /// This view was captured and its page looks complete: move on.
    Accepted {
        /// Page label, if read.
        label: Option<String>,
    },
    /// This view was captured but its page is still incomplete or poorly
    /// read: show the rest of it (another angle, closer, the cut-off part).
    Partial {
        /// Page label, if read.
        label: Option<String>,
    },
    /// Not capturable right now.
    Rejected(CaptureHint),
}

/// Per-region feedback for the overlay.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionFeedback {
    /// Which page.
    pub side: PageSide,
    /// Outline (normalized).
    pub quad: Quad,
    /// State.
    pub state: RegionState,
    /// Advice that does not block capture (glare, cut off, small text, a
    /// finger in the way), most important first.
    pub tip: Option<CaptureHint>,
    /// Parts of this page still unread by any shot, normalized to the frame
    /// (only while the view is the one last captured).
    pub missing: Vec<Quad>,
    /// Where the unread part is, in words ("left side").
    pub where_missing: Option<String>,
}

/// A request to take a full-resolution still.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureRequest {
    /// Id to submit the still with.
    pub trigger_id: u64,
    /// Regions to cut out of the still (normalized; still and frame share the
    /// same field of view).
    pub regions: Vec<(PageSide, Quad)>,
    /// Whether the user asked for it (bypasses stability checks).
    pub manual: bool,
}

/// What to show and do for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameDecision {
    /// Overlay regions.
    pub regions: Vec<RegionFeedback>,
    /// Take a still now, if set.
    pub capture: Option<CaptureRequest>,
    /// Whether the frame is a two-page spread.
    pub is_spread: bool,
    /// Whether the view is steady (motion below the steady threshold).
    pub steady: bool,
    /// Automatic capture is paused until reading catches up.
    pub backlogged: bool,
}

/// Outcome of one page of a still.
#[derive(Clone, Debug, PartialEq)]
struct PageResult {
    /// The still it came from, and whether it is only the early guess from
    /// still processing (replaced by full OCR's result).
    trigger_id: u64,
    provisional: bool,
    label: Option<String>,
    complete: bool,
    /// Unread areas, normalized to the page region.
    missing: Vec<Quad>,
    where_missing: Option<String>,
}

/// What came of one page of a still (all shots of that page so far).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageOutcome {
    /// Page label, if read.
    pub label: Option<String>,
    /// Whether the page is done: all its text read cleanly.
    pub complete: bool,
    /// Areas of the page still unread, normalized to the page region (0-1
    /// across the region's outline), for shading on the live view.
    pub missing: Vec<Quad>,
    /// Where the unread part is, in words ("left side", "bottom"), for the
    /// guidance line.
    pub where_missing: Option<String>,
}

/// The most recent still and what came of it.
#[derive(Clone, Debug, PartialEq)]
struct LastCapture {
    trigger_id: u64,
    at_ms: u64,
    fingerprints: Vec<u64>,
    results: BTreeMap<PageSide, PageResult>,
    retries: u32,
}

/// The capture state machine for one scanning session.
#[derive(Debug)]
pub struct CaptureController {
    config: CaptureConfig,
    next_trigger: u64,
    /// When the current steady stretch started (`None`: moving).
    steady_since: Option<u64>,
    /// Best sharpness seen in the current steady stretch.
    peak_sharpness: f32,
    /// Net displacement (x, y) since the last still, frame pixels.
    displacement: (f32, f32),
    /// Scene change summed over changing frames since the last still.
    changed: f32,
    last: Option<LastCapture>,
    /// Pending stills: trigger id → (requested at, per-side fingerprints).
    pending: BTreeMap<u64, (u64, Vec<(PageSide, u64)>)>,
    manual_request: bool,
    /// Timestamp of the first frame (camera warm-up).
    first_frame_ms: Option<u64>,
    /// The page in view changes epoch on a page turn or a pan away (not on a
    /// hand moving); results are shown for as long as their epoch lasts.
    epoch: u64,
    /// Net displacement of the current burst of movement.
    epoch_displacement: (f32, f32),
    /// Summed scene change of the current burst, and when it last changed.
    burst_change: f32,
    burst_last_ms: u64,
    /// Since when no text has been in view.
    no_text_since: Option<u64>,
    /// Epoch each still was taken in (recent ones).
    trigger_epochs: BTreeMap<u64, u64>,
    /// Results to show: per side, for the current epoch.
    shown: BTreeMap<PageSide, PageResult>,
    /// Pages waiting for full OCR (see [`Self::set_backlog`]).
    backlog: usize,
    /// Brightness of the regions captured so far (recent), to tell paper
    /// from a table.
    paper: Vec<f32>,
}

/// Hamming distance between two 64-bit fingerprints.
#[must_use]
pub const fn hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Maps a quad normalized to `region` (0-1 across its outline) into the
/// frame, bilinearly through the region's corners.
fn within(region: &Quad, area: &Quad) -> Quad {
    let [tl, tr, br, bl] = region.corners;
    let map = |u: f32, v: f32| {
        let lerp = |a: f32, b: f32, t: f32| (b - a).mul_add(t, a);
        let top = (lerp(tl.x, tr.x, u), lerp(tl.y, tr.y, u));
        let bottom = (lerp(bl.x, br.x, u), lerp(bl.y, br.y, u));
        Point {
            x: lerp(top.0, bottom.0, v),
            y: lerp(top.1, bottom.1, v),
        }
    };
    Quad {
        corners: area.corners.map(|corner| map(corner.x, corner.y)),
    }
}

/// The most important problem that blocks capture, if any.
fn blocking_hint(region: &RegionAnalysis) -> Option<CaptureHint> {
    region
        .hints
        .iter()
        .copied()
        .filter(|hint| hint.blocks_capture())
        .min()
}

/// The most important advisory hint.
fn tip(region: &RegionAnalysis) -> Option<CaptureHint> {
    region
        .hints
        .iter()
        .copied()
        .filter(|hint| !hint.blocks_capture())
        .min()
}

impl CaptureController {
    /// Creates a controller.
    #[must_use]
    pub const fn new(config: CaptureConfig) -> Self {
        Self {
            config,
            next_trigger: 1,
            steady_since: None,
            peak_sharpness: 0.0,
            displacement: (0.0, 0.0),
            changed: 0.0,
            last: None,
            pending: BTreeMap::new(),
            manual_request: false,
            first_frame_ms: None,
            epoch: 0,
            epoch_displacement: (0.0, 0.0),
            burst_change: 0.0,
            burst_last_ms: 0,
            no_text_since: None,
            trigger_epochs: BTreeMap::new(),
            shown: BTreeMap::new(),
            backlog: 0,
            paper: Vec::new(),
        }
    }

    /// Number of stills requested but not yet answered with [`Self::still_done`].
    #[must_use]
    pub fn pending_stills(&self) -> usize {
        self.pending.len()
    }

    /// Records the outcome of one page of a requested still: its label and
    /// whether the page (with all shots so far) looks complete. Returns the
    /// analysis fingerprint of that region at request time.
    pub fn region_done(
        &mut self,
        trigger_id: u64,
        side: PageSide,
        outcome: PageOutcome,
    ) -> Option<u64> {
        let fingerprint = self
            .pending
            .get(&trigger_id)
            .and_then(|(_, regions)| regions.iter().find(|(s, _)| *s == side))
            .map(|(_, fingerprint)| *fingerprint);
        // Shown while the page it was taken of is still in view, even when
        // the result arrives long after the still.
        self.show(trigger_id, side, &outcome, false);
        if let Some(last) = self.last.as_mut().filter(|l| l.trigger_id == trigger_id) {
            last.results.insert(
                side,
                PageResult {
                    trigger_id,
                    provisional: false,
                    label: outcome.label,
                    complete: outcome.complete,
                    missing: outcome.missing,
                    where_missing: outcome.where_missing,
                },
            );
        }
        fingerprint
    }

    /// Drops a still that turned out unusable (it did not show what the
    /// preview did): the view is captured again as soon as it is steady.
    pub fn still_rejected(&mut self, trigger_id: u64) {
        self.pending.remove(&trigger_id);
        if self
            .last
            .as_ref()
            .is_some_and(|last| last.trigger_id == trigger_id)
        {
            self.last = None;
        }
    }

    /// Records the early guess for one page of a still, from still processing
    /// (where a hand hid the page), shown until full OCR's result for this or
    /// a later still of the page arrives.
    pub fn region_seen(&mut self, trigger_id: u64, side: PageSide, outcome: &PageOutcome) {
        self.show(trigger_id, side, outcome, true);
    }

    /// Shows an outcome for its page while that page is in view (the still's
    /// epoch), unless a newer still's, or a final, result is already shown.
    fn show(&mut self, trigger_id: u64, side: PageSide, outcome: &PageOutcome, provisional: bool) {
        if self.trigger_epochs.get(&trigger_id) != Some(&self.epoch) {
            return;
        }
        let stale = self.shown.get(&side).is_some_and(|current| {
            current.trigger_id > trigger_id
                || (current.trigger_id == trigger_id && provisional && !current.provisional)
        });
        if stale {
            return;
        }
        self.shown.insert(
            side,
            PageResult {
                trigger_id,
                provisional,
                label: outcome.label.clone(),
                complete: outcome.complete,
                missing: outcome.missing.clone(),
                where_missing: outcome.where_missing.clone(),
            },
        );
    }

    /// Marks a still as fully handled (processed, failed or abandoned).
    pub fn still_done(&mut self, trigger_id: u64) {
        self.pending.remove(&trigger_id);
    }

    /// Sets how many pages are waiting for full OCR; at
    /// [`CaptureConfig::max_backlog`] automatic capture pauses.
    pub const fn set_backlog(&mut self, pages: usize) {
        self.backlog = pages;
    }

    /// Requests a capture with the next frame regardless of stability.
    pub const fn request_manual(&mut self) {
        self.manual_request = true;
    }

    fn expire(&mut self, now_ms: u64) {
        let timeout = self.config.still_timeout_ms;
        self.pending
            .retain(|_, (at, _)| now_ms.saturating_sub(*at) < timeout);
    }

    /// Whether the view differs from the last still's (motion or content).
    fn moved_since_capture(&self, analysis: &FrameAnalysis) -> bool {
        let Some(last) = &self.last else {
            return true;
        };
        #[allow(clippy::cast_precision_loss)] // frame widths are small
        let moved_px = self.config.moved_fraction * analysis.width as f32;
        // After a partial result, a hand moving off the unread part is enough.
        let partial = last.results.values().any(|result| !result.complete);
        let change_needed = if partial {
            self.config.partial_moved_change
        } else {
            self.config.moved_change
        };
        if self.displacement.0.hypot(self.displacement.1) >= moved_px
            || self.changed >= change_needed
        {
            return true;
        }
        // Content change without (seen) motion: same page count, a page differs.
        analysis.regions.len() == last.fingerprints.len()
            && analysis
                .regions
                .iter()
                .zip(&last.fingerprints)
                .any(|(region, old)| {
                    hamming(region.fingerprint, *old) > self.config.new_view_hamming
                })
    }

    /// Updates steadiness; returns (steady, steady for ms, sharp enough).
    fn track_steadiness(&mut self, analysis: &FrameAnalysis) -> (bool, u64, bool) {
        let now = analysis.timestamp_ms;
        self.displacement.0 += analysis.shift_x;
        self.displacement.1 += analysis.shift_y;
        self.epoch_displacement.0 += analysis.shift_x;
        self.epoch_displacement.1 += analysis.shift_y;
        if analysis.change > self.config.steady_change {
            self.changed += analysis.change;
        }
        self.track_page(analysis);
        let steady = analysis.shift() <= self.config.steady_shift_px
            && analysis.change <= self.config.steady_change;
        if steady {
            if self.steady_since.is_none() {
                self.steady_since = Some(now);
                self.peak_sharpness = 0.0;
            }
        } else {
            self.steady_since = None;
        }
        let sharpness = analysis
            .regions
            .iter()
            .filter(|region| region.metrics.text_density >= self.config.min_text_density)
            .map(|region| region.metrics.sharpness)
            .fold(f32::INFINITY, f32::min);
        let sharpness = if sharpness.is_finite() {
            sharpness
        } else {
            0.0
        };
        self.peak_sharpness = self.peak_sharpness.max(sharpness);
        let steady_for = self
            .steady_since
            .map_or(0, |since| now.saturating_sub(since));
        let sharp = sharpness >= self.config.peak_fraction * self.peak_sharpness
            || steady_for >= self.config.max_focus_wait_ms;
        (steady, steady_for, sharp)
    }

    /// Starts a new epoch when another page comes into view: a page turn (a
    /// big burst of scene change, or one frame changing a lot), a pan away,
    /// or no text in view for a while. A hand moving over the page does none
    /// of these, so results stay shown while it moves.
    fn track_page(&mut self, analysis: &FrameAnalysis) {
        let now = analysis.timestamp_ms;
        let mut turned = analysis.change >= self.config.page_turn_peak;
        let moving = analysis.change > self.config.steady_change
            || analysis.shift() > self.config.steady_shift_px;
        if moving {
            if now.saturating_sub(self.burst_last_ms) > self.config.burst_gap_ms {
                self.burst_change = 0.0;
                self.epoch_displacement = (0.0, 0.0);
            }
            self.burst_last_ms = now;
            if analysis.change > self.config.steady_change {
                self.burst_change += analysis.change;
            }
            turned |= self.burst_change >= self.config.page_turn_change;
        }
        // Displacement of this burst (slow drift between bursts is ignored).
        #[allow(clippy::cast_precision_loss)] // frame widths are small
        let pan = self.config.pan_fraction * analysis.width as f32;
        let panned = moving && self.epoch_displacement.0.hypot(self.epoch_displacement.1) >= pan;
        let has_text = analysis
            .regions
            .iter()
            .any(|region| region.metrics.text_density >= self.config.min_text_density);
        let gone = if has_text {
            self.no_text_since = None;
            false
        } else {
            now.saturating_sub(*self.no_text_since.get_or_insert(now)) >= self.config.no_text_ms
        };
        if turned || panned || gone {
            if !self.shown.is_empty() {
                log::debug!("capture.page_left turned={turned} panned={panned} gone={gone}");
            }
            self.epoch += 1;
            self.epoch_displacement = (0.0, 0.0);
            self.burst_change = 0.0;
            self.shown.clear();
        }
    }

    /// Median brightness of the page regions captured recently, once there
    /// are a few.
    fn paper_brightness(&self) -> Option<f32> {
        if self.paper.len() < 2 {
            return None;
        }
        let mut values = self.paper.clone();
        values.sort_by(f32::total_cmp);
        Some(values[values.len() / 2])
    }

    /// Whether the last still of this (unmoved) view should be re-shot.
    fn retry_due(&self, now: u64) -> bool {
        self.last.as_ref().is_some_and(|last| {
            !self.pending.contains_key(&last.trigger_id)
                && !last.results.is_empty()
                && last.results.values().any(|result| !result.complete)
                && last.retries < self.config.max_retries
                && now.saturating_sub(last.at_ms) >= self.config.retry_ms
        })
    }

    /// The captured result to show for a region of the unmoved last view.
    fn result_for(&self, side: PageSide) -> Option<&PageResult> {
        self.shown.get(&side).or_else(|| {
            // Detection flickered (spread vs single): one result stands for all.
            (self.shown.len() == 1)
                .then(|| self.shown.values().next())
                .flatten()
        })
    }

    /// Decides what to show and whether to capture for one analyzed frame.
    pub fn on_frame(&mut self, analysis: &FrameAnalysis) -> FrameDecision {
        let now = analysis.timestamp_ms;
        self.expire(now);
        let warmed_up =
            now.saturating_sub(*self.first_frame_ms.get_or_insert(now)) >= self.config.warmup_ms;
        let (steady, steady_for, sharp) = self.track_steadiness(analysis);
        let moved = self.moved_since_capture(analysis);
        let pending_view = !moved
            && self
                .last
                .as_ref()
                .is_some_and(|last| self.pending.contains_key(&last.trigger_id));
        let blocked = analysis
            .regions
            .iter()
            .any(|region| blocking_hint(region).is_some());
        // Worth a photo: a page, i.e. text that is not mostly hidden, on
        // paper as bright as the pages captured so far.
        let paper = self.paper_brightness();
        let has_text = analysis.regions.iter().any(|region| {
            region.metrics.text_density >= self.config.min_text_density
                && region.metrics.occlusion <= self.config.max_capture_occlusion
                && paper.map_or(
                    region.metrics.brightness >= self.config.min_brightness_unknown
                        && region.metrics.occlusion <= self.config.max_occlusion_unknown,
                    |paper| region.metrics.brightness >= paper * self.config.min_paper_brightness,
                )
        });
        let settled = steady && steady_for >= self.config.settle_ms && !blocked && has_text;
        let retry = !moved && self.retry_due(now);
        let backlogged = self.backlog >= self.config.max_backlog;
        let wants_capture =
            settled && sharp && warmed_up && !backlogged && (moved || retry) && !pending_view;

        let mut regions: Vec<RegionFeedback> = analysis
            .regions
            .iter()
            .map(|region| {
                let state = if pending_view {
                    RegionState::Processing
                } else if let Some(result) = self.result_for(region.side) {
                    if result.complete {
                        RegionState::Accepted {
                            label: result.label.clone(),
                        }
                    } else {
                        RegionState::Partial {
                            label: result.label.clone(),
                        }
                    }
                } else if let Some(hint) = blocking_hint(region) {
                    RegionState::Rejected(hint)
                } else if !steady {
                    RegionState::Rejected(CaptureHint::HoldStill)
                } else if region.metrics.text_density < self.config.min_text_density {
                    RegionState::Settling
                } else if wants_capture {
                    RegionState::Ready
                } else {
                    RegionState::Settling
                };
                let unread = self
                    .result_for(region.side)
                    .filter(|result| !result.complete);
                RegionFeedback {
                    side: region.side,
                    quad: region.quad,
                    state,
                    tip: tip(region),
                    missing: unread.map_or_else(Vec::new, |result| {
                        result
                            .missing
                            .iter()
                            .map(|area| within(&region.quad, area))
                            .collect()
                    }),
                    where_missing: unread.and_then(|result| result.where_missing.clone()),
                }
            })
            .collect();

        let manual = std::mem::take(&mut self.manual_request);
        let can_capture = self.pending.len() < self.config.max_pending_stills;
        let capture = if (manual || wants_capture) && can_capture {
            Some(self.request(analysis, manual, retry && !manual))
        } else {
            None
        };
        if capture.is_some() {
            for region in &mut regions {
                region.state = RegionState::Processing;
            }
        }

        FrameDecision {
            regions,
            capture,
            is_spread: analysis.is_spread,
            steady,
            backlogged,
        }
    }

    fn request(&mut self, analysis: &FrameAnalysis, manual: bool, retry: bool) -> CaptureRequest {
        let trigger_id = self.next_trigger;
        self.next_trigger += 1;
        let now = analysis.timestamp_ms;
        let request_regions = if analysis.regions.is_empty() {
            vec![(PageSide::Single, Quad::FULL)]
        } else {
            analysis.regions.iter().map(|r| (r.side, r.quad)).collect()
        };
        self.pending.insert(
            trigger_id,
            (
                now,
                analysis
                    .regions
                    .iter()
                    .map(|r| (r.side, r.fingerprint))
                    .collect(),
            ),
        );
        let retries = if retry {
            self.last.as_ref().map_or(0, |last| last.retries + 1)
        } else {
            0
        };
        self.last = Some(LastCapture {
            trigger_id,
            at_ms: now,
            fingerprints: analysis.regions.iter().map(|r| r.fingerprint).collect(),
            results: BTreeMap::new(),
            retries,
        });
        self.displacement = (0.0, 0.0);
        self.changed = 0.0;
        self.trigger_epochs.insert(trigger_id, self.epoch);
        // Learn what paper looks like from automatic captures of text.
        if !manual {
            for region in &analysis.regions {
                if region.metrics.text_density >= 2.0 * self.config.min_text_density {
                    self.paper.push(region.metrics.brightness);
                }
            }
            let excess = self.paper.len().saturating_sub(16);
            self.paper.drain(..excess);
        }
        while self.trigger_epochs.len() > 64 {
            self.trigger_epochs.pop_first();
        }
        log::debug!("capture.trigger id={trigger_id} manual={manual} retry={retries}");
        CaptureRequest {
            trigger_id,
            regions: request_regions,
            manual,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bocr_vision_models::FrameMetrics;
    use std::collections::BTreeSet;

    fn region(side: PageSide, fingerprint: u64, hints: Vec<CaptureHint>) -> RegionAnalysis {
        RegionAnalysis {
            side,
            quad: Quad::FULL,
            metrics: FrameMetrics {
                text_density: 0.4,
                sharpness: 3000.0,
                // Real pages measured 180-212.
                brightness: 200.0,
                ..FrameMetrics::default()
            },
            fingerprint,
            hints,
        }
    }

    /// The default config without camera warm-up (tests start at t = 0).
    fn config() -> CaptureConfig {
        CaptureConfig {
            warmup_ms: 0,
            ..CaptureConfig::default()
        }
    }

    fn outcome(label: Option<&str>, complete: bool) -> PageOutcome {
        PageOutcome {
            label: label.map(str::to_string),
            complete,
            ..PageOutcome::default()
        }
    }

    fn frame(timestamp_ms: u64, regions: Vec<RegionAnalysis>) -> FrameAnalysis {
        FrameAnalysis {
            timestamp_ms,
            width: 1280,
            height: 720,
            is_spread: regions.len() == 2,
            global_motion: 0.0,
            shift_x: 0.0,
            shift_y: 0.0,
            change: 0.0,
            regions,
        }
    }

    /// The camera moving by `motion` px per frame while the view changes.
    fn moving(mut analysis: FrameAnalysis, motion: f32) -> FrameAnalysis {
        analysis.shift_x = motion;
        analysis.change = motion * 2.0;
        analysis
    }

    fn spread(timestamp_ms: u64, left: u64, right: u64) -> FrameAnalysis {
        frame(
            timestamp_ms,
            vec![
                region(PageSide::Left, left, vec![]),
                region(PageSide::Right, right, vec![]),
            ],
        )
    }

    fn single(timestamp_ms: u64, fingerprint: u64) -> FrameAnalysis {
        frame(
            timestamp_ms,
            vec![region(PageSide::Single, fingerprint, vec![])],
        )
    }

    /// Feeds frames from `from` to `to` (every 66 ms); answers stills at once
    /// with `complete`. Returns the trigger ids.
    fn run(
        controller: &mut CaptureController,
        from: u64,
        to: u64,
        make: impl Fn(u64) -> FrameAnalysis,
        complete: bool,
    ) -> Vec<u64> {
        let mut triggers = Vec::new();
        for t in (from..to).step_by(66) {
            let analysis = make(t);
            if let Some(request) = controller.on_frame(&analysis).capture {
                for (side, _) in &request.regions {
                    controller.region_done(request.trigger_id, *side, outcome(Some("7"), complete));
                }
                controller.still_done(request.trigger_id);
                triggers.push(request.trigger_id);
            }
        }
        triggers
    }

    #[test]
    fn captures_once_after_settling() {
        let mut controller = CaptureController::new(config());
        let mut requests = Vec::new();
        for t in (0..3000).step_by(66) {
            if let Some(request) = controller.on_frame(&spread(t, 0xAAAA, 0x5555)).capture {
                requests.push((t, request.clone()));
                controller.region_done(request.trigger_id, PageSide::Left, outcome(None, true));
                controller.region_done(request.trigger_id, PageSide::Right, outcome(None, true));
                controller.still_done(request.trigger_id);
            }
        }
        assert_eq!(requests.len(), 1, "{requests:?}");
        assert!(requests[0].0 >= 350);
        assert_eq!(requests[0].1.regions.len(), 2);
    }

    #[test]
    fn complete_result_shows_accepted_until_the_camera_moves() {
        let mut controller = CaptureController::new(config());
        run(&mut controller, 0, 1000, |t| single(t, 1), true);
        let decision = controller.on_frame(&single(1066, 1));
        assert_eq!(
            decision.regions[0].state,
            RegionState::Accepted {
                label: Some("7".into())
            }
        );
        // Move (page turn) and settle on the next page: captured again.
        let moved = run(
            &mut controller,
            1100,
            1500,
            |t| moving(single(t, 2), 20.0),
            true,
        );
        assert_eq!(moved, Vec::<u64>::new());
        let next = run(&mut controller, 1500, 2500, |t| single(t, 2), true);
        assert_eq!(next.len(), 1);
    }

    #[test]
    fn similar_looking_pages_are_still_captured_after_a_page_turn() {
        // Dense text pages hash alike; the motion of the turn decides.
        let mut controller = CaptureController::new(config());
        let first = run(&mut controller, 0, 1000, |t| single(t, 0xFFFF), true);
        run(
            &mut controller,
            1000,
            1400,
            |t| moving(single(t, 0xFFFF), 15.0),
            true,
        );
        let second = run(&mut controller, 1400, 2400, |t| single(t, 0xFFFE), true);
        assert_eq!((first.len(), second.len()), (1, 1));
    }

    #[test]
    fn partial_result_asks_for_more_and_reshoots_a_held_view() {
        let mut controller = CaptureController::new(config());
        let triggers = run(&mut controller, 0, 12_000, |t| single(t, 1), false);
        // First shot, then max_retries re-shoots, each after retry_ms.
        assert_eq!(triggers.len(), 3, "{triggers:?}");
        let decision = controller.on_frame(&single(12_066, 1));
        assert_eq!(
            decision.regions[0].state,
            RegionState::Partial {
                label: Some("7".into())
            }
        );
    }

    #[test]
    fn advisory_hints_do_not_block_and_show_as_tips() {
        let mut controller = CaptureController::new(config());
        let make = |t| {
            frame(
                t,
                vec![region(
                    PageSide::Single,
                    3,
                    vec![
                        CaptureHint::ReduceGlare,
                        CaptureHint::MoveBack,
                        CaptureHint::Occluded,
                    ],
                )],
            )
        };
        let decision = controller.on_frame(&make(0));
        assert_eq!(decision.regions[0].tip, Some(CaptureHint::ReduceGlare));
        assert_eq!(run(&mut controller, 66, 1000, make, true).len(), 1);
    }

    #[test]
    fn blocking_hint_shows_and_never_captures() {
        let mut controller = CaptureController::new(config());
        for t in (0..2000).step_by(66) {
            let decision = controller.on_frame(&frame(
                t,
                vec![region(PageSide::Single, 1, vec![CaptureHint::TooDark])],
            ));
            assert!(decision.capture.is_none());
            assert_eq!(
                decision.regions[0].state,
                RegionState::Rejected(CaptureHint::TooDark)
            );
        }
    }

    #[test]
    fn detection_flicker_does_not_restart_settling() {
        let mut controller = CaptureController::new(config());
        let triggers = run(
            &mut controller,
            0,
            700,
            |t| {
                if (t / 66).is_multiple_of(2) {
                    spread(t, 1, 2)
                } else {
                    single(t, 3)
                }
            },
            true,
        );
        assert_eq!(triggers.len(), 1);
    }

    #[test]
    fn hand_tremor_counts_as_steady_and_does_not_add_up_to_a_new_view() {
        let mut controller = CaptureController::new(config());
        let tremble = |t: u64| {
            let mut analysis = single(t, 1);
            // ±2.5 px back and forth, as a held phone does.
            let even = (t / 66).is_multiple_of(2);
            analysis.shift_x = if even { 2.5 } else { -2.5 };
            analysis.shift_y = if even { 1.0 } else { -1.0 };
            analysis.change = 5.0;
            analysis
        };
        let triggers = run(&mut controller, 0, 2500, tremble, true);
        assert_eq!(triggers.len(), 1, "{triggers:?}");
    }

    #[test]
    fn panning_to_another_part_of_the_page_is_a_new_view() {
        let mut controller = CaptureController::new(config());
        run(&mut controller, 0, 1000, |t| single(t, 1), false);
        // Slide down the page: 30 px per frame for ~10 frames, little change.
        run(
            &mut controller,
            1000,
            1660,
            |t| {
                let mut analysis = single(t, 1);
                analysis.shift_y = 30.0;
                analysis
            },
            false,
        );
        let second = run(&mut controller, 1660, 2600, |t| single(t, 1), false);
        assert_eq!(second.len(), 1);
    }

    #[test]
    fn motion_shows_hold_still() {
        let mut controller = CaptureController::new(config());
        let decision = controller.on_frame(&moving(single(0, 1), 20.0));
        assert_eq!(
            decision.regions[0].state,
            RegionState::Rejected(CaptureHint::HoldStill)
        );
        assert!(!decision.steady);
    }

    #[test]
    fn waits_for_the_sharpest_frame() {
        let mut controller = CaptureController::new(config());
        let make = |t: u64| {
            let mut analysis = single(t, 1);
            // Focus hunting: sharp at 200 ms, soft afterwards until 600 ms.
            analysis.regions[0].metrics.sharpness =
                if t == 198 || t >= 594 { 3000.0 } else { 1500.0 };
            analysis
        };
        let mut first = None;
        for t in (0..1500).step_by(66) {
            if controller.on_frame(&make(t)).capture.is_some() {
                first = Some(t);
                break;
            }
        }
        assert_eq!(first, Some(594));
    }

    #[test]
    fn backpressure_holds_captures_until_stills_finish() {
        let config = CaptureConfig {
            max_pending_stills: 1,
            ..config()
        };
        let mut controller = CaptureController::new(config);
        let mut first = None;
        for t in (0..1000).step_by(66) {
            if let Some(request) = controller.on_frame(&spread(t, 1, 2)).capture {
                first = Some(request.trigger_id);
            }
        }
        let first = first.expect("first capture");
        // Turn the page while the first still is pending: no capture.
        for t in (1000..1300).step_by(66) {
            assert!(
                controller
                    .on_frame(&moving(spread(t, 9, 9), 20.0))
                    .capture
                    .is_none()
            );
        }
        for t in (1300..2000).step_by(66) {
            assert!(controller.on_frame(&spread(t, 9, 9)).capture.is_none());
        }
        controller.still_done(first);
        let resumed = (2000..3000)
            .step_by(66)
            .any(|t| controller.on_frame(&spread(t, 9, 9)).capture.is_some());
        assert!(resumed);
    }

    #[test]
    fn region_done_returns_the_request_fingerprint() {
        let mut controller = CaptureController::new(config());
        let mut trigger = None;
        for t in (0..1000).step_by(66) {
            if let Some(request) = controller.on_frame(&single(t, 0x1234)).capture {
                trigger = Some(request.trigger_id);
            }
        }
        let trigger = trigger.expect("capture");
        assert_eq!(
            controller.region_done(trigger, PageSide::Single, outcome(Some("9"), true)),
            Some(0x1234)
        );
    }

    #[test]
    fn regions_without_text_are_never_captured() {
        let mut controller = CaptureController::new(config());
        let mut blank = region(PageSide::Single, 7, vec![]);
        blank.metrics.text_density = 0.0;
        for t in (0..2000).step_by(66) {
            let decision = controller.on_frame(&frame(t, vec![blank.clone()]));
            assert!(decision.capture.is_none());
            assert_eq!(decision.regions[0].state, RegionState::Settling);
        }
    }

    #[test]
    fn manual_request_captures_immediately() {
        let mut controller = CaptureController::new(config());
        controller.request_manual();
        let decision = controller.on_frame(&frame(0, vec![]));
        let request = decision.capture.expect("manual capture");
        assert!(request.manual);
        assert_eq!(request.regions, vec![(PageSide::Single, Quad::FULL)]);
    }

    #[test]
    fn lost_stills_expire() {
        let mut controller = CaptureController::new(config());
        controller.request_manual();
        let _ = controller.on_frame(&frame(0, vec![]));
        assert_eq!(controller.pending_stills(), 1);
        let _ = controller.on_frame(&frame(9_000, vec![]));
        assert_eq!(controller.pending_stills(), 0);
    }

    #[test]
    fn no_automatic_capture_while_the_camera_warms_up() {
        let mut controller = CaptureController::new(CaptureConfig::default());
        let early = run(&mut controller, 0, 1_100, |t| single(t, 1), true);
        assert_eq!(early, Vec::<u64>::new());
        let later = run(&mut controller, 1_100, 2_000, |t| single(t, 1), true);
        assert_eq!(later.len(), 1);
    }

    #[test]
    fn moving_a_hand_off_a_partial_page_captures_without_waiting() {
        let mut controller = CaptureController::new(config());
        // First shot: page partly hidden by a hand.
        let first = run(&mut controller, 0, 700, |t| single(t, 1), false);
        assert_eq!(first.len(), 1);
        // The hand moves (scene change, no camera motion), then stays still:
        // captured again well before the 3 s re-shoot.
        let moving = |t: u64| {
            let mut analysis = single(t, 1);
            analysis.change = 14.0;
            analysis
        };
        run(&mut controller, 700, 900, moving, false);
        let second = run(&mut controller, 900, 1_700, |t| single(t, 1), false);
        assert_eq!(second.len(), 1, "{second:?}");
    }

    #[test]
    fn a_rejected_still_is_retaken_at_once() {
        let mut controller = CaptureController::new(config());
        let mut taken = Vec::new();
        for t in (0..2_000).step_by(66) {
            if let Some(request) = controller.on_frame(&single(t, 1)).capture {
                taken.push(t);
                if taken.len() == 1 {
                    controller.still_rejected(request.trigger_id);
                } else {
                    controller.still_done(request.trigger_id);
                }
            }
        }
        assert_eq!(taken.len(), 2, "{taken:?}");
        assert!(taken[1] - taken[0] < 200, "{taken:?}");
    }

    #[test]
    fn unread_areas_are_mapped_onto_the_live_page() {
        let mut controller = CaptureController::new(config());
        let mut quad = Quad::FULL;
        quad.corners = [
            Point { x: 0.2, y: 0.1 },
            Point { x: 0.8, y: 0.1 },
            Point { x: 0.8, y: 0.9 },
            Point { x: 0.2, y: 0.9 },
        ];
        let make = |t: u64| {
            let mut analysis = single(t, 1);
            analysis.regions[0].quad = quad;
            analysis
        };
        let left_half = Quad {
            corners: [
                Point { x: 0.0, y: 0.0 },
                Point { x: 0.5, y: 0.0 },
                Point { x: 0.5, y: 1.0 },
                Point { x: 0.0, y: 1.0 },
            ],
        };
        let mut trigger = None;
        for t in (0..700).step_by(66) {
            if let Some(request) = controller.on_frame(&make(t)).capture {
                trigger = Some(request.trigger_id);
            }
        }
        let trigger = trigger.expect("capture");
        controller.region_done(
            trigger,
            PageSide::Single,
            PageOutcome {
                label: Some("7".into()),
                complete: false,
                missing: vec![left_half],
                where_missing: Some("left side".into()),
            },
        );
        controller.still_done(trigger);
        let decision = controller.on_frame(&make(800));
        let region = &decision.regions[0];
        assert_eq!(region.where_missing.as_deref(), Some("left side"));
        let corners = region.missing[0].corners;
        assert!((corners[0].x - 0.2).abs() < 1e-5 && (corners[1].x - 0.5).abs() < 1e-5);
        assert!((corners[2].y - 0.9).abs() < 1e-5);
    }

    #[test]
    fn a_late_result_shows_on_its_page_even_after_the_hand_moved() {
        let mut controller = CaptureController::new(config());
        let mut trigger = None;
        for t in (0..700).step_by(66) {
            if let Some(request) = controller.on_frame(&single(t, 1)).capture {
                trigger = Some(request.trigger_id);
                controller.still_done(request.trigger_id);
            }
        }
        let trigger = trigger.expect("capture");
        // The hand moves over the page while OCR is still reading.
        for t in (700..1_000).step_by(66) {
            let mut analysis = single(t, 1);
            analysis.change = 14.0;
            controller.on_frame(&analysis);
        }
        // The result arrives late: still shown, the page has not changed.
        controller.region_done(trigger, PageSide::Single, outcome(Some("7"), true));
        let decision = controller.on_frame(&single(1_100, 1));
        assert_eq!(
            decision.regions[0].state,
            RegionState::Accepted {
                label: Some("7".into())
            }
        );
    }

    #[test]
    fn a_page_turn_clears_the_shown_result() {
        let mut controller = CaptureController::new(config());
        run(&mut controller, 0, 700, |t| single(t, 1), true);
        assert!(matches!(
            controller.on_frame(&single(700, 1)).regions[0].state,
            RegionState::Accepted { .. }
        ));
        // Turning the page: big scene change (real turns peak at 65-110).
        for t in (766..1_100).step_by(66) {
            let mut analysis = single(t, 2);
            analysis.change = 60.0;
            controller.on_frame(&analysis);
        }
        let decision = controller.on_frame(&single(1_166, 2));
        assert!(!matches!(
            decision.regions[0].state,
            RegionState::Accepted { .. } | RegionState::Partial { .. }
        ));
    }

    #[test]
    fn capture_pauses_while_reading_is_behind() {
        let mut controller = CaptureController::new(config());
        controller.set_backlog(3);
        let mut backlogged = false;
        for t in (0..1_500).step_by(66) {
            let decision = controller.on_frame(&single(t, 1));
            assert!(decision.capture.is_none());
            backlogged |= decision.backlogged;
        }
        assert!(backlogged);
        controller.set_backlog(1);
        assert_eq!(
            run(&mut controller, 1_500, 2_200, |t| single(t, 1), true).len(),
            1
        );
    }

    /// On the user's recorded session 3, replays the live frames: shots of the
    /// same page must fall in one epoch (its result stays shown while the hand
    /// moves) and different pages in different epochs.
    #[test]
    #[ignore = "needs local recorded fixtures"]
    fn recorded_session_pages_keep_their_epoch() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/recorded/marriage-family-life/session-3/frames.jsonl");
        let Ok(frames) = std::fs::read_to_string(path) else {
            return;
        };
        let mut controller = CaptureController::new(CaptureConfig::default());
        let mut epoch_of = BTreeMap::new();
        for line in frames.lines() {
            let record: serde_json::Value = serde_json::from_str(line).expect("frame");
            let analysis: FrameAnalysis =
                serde_json::from_value(record["analysis"].clone()).expect("analysis");
            controller.on_frame(&analysis);
            if let Some(trigger) = record["capture"].as_u64() {
                epoch_of.insert(trigger, controller.epoch);
            }
        }
        // Page of each recorded capture (from the session's pages.json).
        let pages: [(&str, &[u64]); 4] = [
            ("5", &[2, 3, 4, 5, 6]),
            ("6", &[7, 8, 9, 10]),
            ("7", &[11, 12]),
            ("8", &[15, 16]),
        ];
        let mut epochs = Vec::new();
        for (label, triggers) in pages {
            let mine: BTreeSet<u64> = triggers.iter().map(|t| epoch_of[t]).collect();
            assert_eq!(
                mine.len(),
                1,
                "p. {label} spans epochs {mine:?}: {epoch_of:?}"
            );
            epochs.push(*mine.first().expect("epoch"));
        }
        let distinct: BTreeSet<u64> = epochs.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            epochs.len(),
            "pages share an epoch: {epoch_of:?}"
        );
    }

    #[test]
    fn the_early_guess_shows_at_once_and_full_results_replace_it() {
        let mut controller = CaptureController::new(config());
        let mut triggers = Vec::new();
        for t in (0..700).step_by(66) {
            if let Some(request) = controller.on_frame(&single(t, 1)).capture {
                triggers.push(request.trigger_id);
                controller.still_done(request.trigger_id);
            }
        }
        let first = triggers[0];
        let hand = PageOutcome {
            label: Some("7".into()),
            complete: false,
            missing: vec![Quad::FULL],
            where_missing: Some("left side".into()),
        };
        controller.region_seen(first, PageSide::Single, &hand);
        let decision = controller.on_frame(&single(800, 1));
        assert_eq!(
            decision.regions[0].where_missing.as_deref(),
            Some("left side")
        );
        assert!(matches!(
            decision.regions[0].state,
            RegionState::Partial { .. }
        ));
        // Full OCR of the same still: done.
        controller.region_done(first, PageSide::Single, outcome(Some("7"), true));
        assert!(matches!(
            controller.on_frame(&single(866, 1)).regions[0].state,
            RegionState::Accepted { .. }
        ));
        // A late early-guess for the same still never undoes the final result.
        controller.region_seen(
            first,
            PageSide::Single,
            &PageOutcome {
                missing: vec![Quad::FULL],
                ..PageOutcome::default()
            },
        );
        assert!(matches!(
            controller.on_frame(&single(932, 1)).regions[0].state,
            RegionState::Accepted { .. }
        ));
    }

    #[test]
    fn a_view_that_is_mostly_hidden_is_not_captured() {
        let mut controller = CaptureController::new(config());
        let make = |t: u64| {
            let mut analysis = single(t, 1);
            analysis.regions[0].metrics.occlusion = 0.6;
            analysis
        };
        assert_eq!(
            run(&mut controller, 0, 1_500, make, true),
            Vec::<u64>::new()
        );
        // A hand covering a third of the page is a normal shot.
        let partly = |t: u64| {
            let mut analysis = single(t, 1);
            analysis.regions[0].metrics.occlusion = 0.3;
            analysis
        };
        assert_eq!(run(&mut controller, 1_500, 2_300, partly, true).len(), 1);
    }

    #[test]
    fn the_table_seen_while_turning_a_page_is_not_photographed() {
        let mut controller = CaptureController::new(config());
        let page = |t: u64| {
            let mut analysis = single(t, 1);
            analysis.regions[0].metrics.brightness = 200.0;
            analysis
        };
        // Two pages captured: paper is ~200.
        run(&mut controller, 0, 700, page, true);
        run(&mut controller, 700, 1_000, |t| moving(page(t), 60.0), true);
        run(
            &mut controller,
            1_000,
            1_700,
            |t| {
                let mut analysis = page(t);
                analysis.regions[0].fingerprint = 2;
                analysis
            },
            true,
        );
        // Panning over the table: darker, with some texture.
        let table = |t: u64| {
            let mut analysis = single(t, 9);
            analysis.regions[0].metrics.brightness = 110.0;
            analysis.regions[0].metrics.text_density = 0.5;
            analysis
        };
        run(
            &mut controller,
            1_700,
            2_000,
            |t| moving(table(t), 60.0),
            true,
        );
        assert_eq!(
            run(&mut controller, 2_000, 3_500, table, true),
            Vec::<u64>::new()
        );
    }

    /// Replays the live frames of the user's sessions: every photo the
    /// controller takes now must be of a page (text on paper), and pages are
    /// still photographed.
    #[test]
    #[ignore = "needs local recorded fixtures"]
    fn recorded_sessions_only_photograph_pages() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/recorded/marriage-family-life");
        for session in ["session-3", "session-4", "session-5"] {
            let Ok(frames) = std::fs::read_to_string(root.join(session).join("frames.jsonl"))
            else {
                continue;
            };
            let mut controller = CaptureController::new(CaptureConfig::default());
            let (mut pages, mut strays) = (0, Vec::new());
            for line in frames.lines() {
                let record: serde_json::Value = serde_json::from_str(line).expect("frame");
                let analysis: FrameAnalysis =
                    serde_json::from_value(record["analysis"].clone()).expect("analysis");
                if let Some(request) = controller.on_frame(&analysis).capture {
                    controller.still_done(request.trigger_id);
                    // A page: real text on paper. Pages measured density
                    // >= 0.49 and brightness 126-212 (shaded by a hand in
                    // dimmer light); the table 0.03-0.52 and 105-112.
                    let page = analysis.regions.iter().any(|region| {
                        region.metrics.text_density >= 0.3 && region.metrics.brightness >= 120.0
                    });
                    if page {
                        pages += 1;
                    } else {
                        strays.push(analysis.timestamp_ms);
                    }
                }
            }
            eprintln!("{session}: {pages} page photos, stray {strays:?}");
            assert!(
                strays.is_empty(),
                "{session}: photos of no page at {strays:?}"
            );
            assert!(pages >= 8, "{session}: only {pages} page photos");
        }
    }
}
