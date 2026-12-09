#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Live capture pipeline for bocr.
//!
//! * [`controller`]: decides from analysis frames when to take a still and
//!   what the overlay shows (pure, deterministic).
//! * [`cores`]: keeps the pipeline threads on the fast CPU cores.
//! * [`pipeline`]: processes stills in the background (page cut-out, fast
//!   margin pass, persistence, full OCR) with bounded queues.

pub mod controller;
pub mod cores;
pub mod pipeline;

pub use controller::{
    CaptureConfig, CaptureController, CaptureRequest, FrameDecision, PageOutcome, RegionFeedback,
    RegionState, hamming,
};
pub use cores::{performance_cores, pin_current_thread};
pub use pipeline::{
    ObservationId, PageProcessor, PageReader, PageSink, Pipeline, PipelineConfig, PipelineError,
    StageTimings, StillJob,
};
