#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Platform-neutral app core for the bocr mobile apps.
//!
//! [`App`] owns the library, the OCR pool and the derived (solved) state of
//! each book. [`ScanSession`] runs the live capture pipeline. The UniFFI layer
//! (`bocr_mobile_ffi`) is a thin conversion facade over these.

mod app;
pub mod diagnostics;
mod error;
mod events;
mod export;
pub mod overview;
pub mod replay;
mod scan;
mod voices;

pub use app::{App, AppConfig, BookListing, ExportFormat, PageDetail, Shot, now_ms};
pub use error::{CoreError, Result};
pub use events::ScanEvent;
pub use overview::{Coverage, CoverageCell, CoverageState, Derived};
pub use scan::{FrameFeedback, PIPELINE_VERSION, ScanSession};
pub use voices::{Voice, speakers};
