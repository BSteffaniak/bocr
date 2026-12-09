//! Replaying a recorded scan session (see [`crate::diagnostics`]) through the
//! current pipeline, to measure changes against real captures.

use std::path::{Path, PathBuf};
use std::time::Duration;

use bocr_vision_models::{PageSide, Quad};
use serde::Deserialize;

use crate::app::{App, AppConfig, now_ms};
use crate::error::{CoreError, Result};

/// Longest wait for a busy pipeline to take one still.
const BUSY_LIMIT_MS: i64 = 600_000;

#[derive(Deserialize)]
struct RequestRecord {
    regions: Vec<(PageSide, Quad)>,
}

/// Where a replay put its results.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replay {
    /// The replay's own session record (same layout as the recorded one:
    /// `pages.json`, `book.txt`, `reading-*.json`, ...).
    pub session_dir: PathBuf,
    /// Stills replayed.
    pub stills: usize,
}

/// Replays every still of the recorded session in `recorded` (a
/// `session-<id>` directory), cut into the regions recorded for it, through a
/// fresh library under `out`, with diagnostics on.
///
/// # Errors
///
/// * the recorded session cannot be read, the library cannot be opened, or OCR
///   cannot start
pub fn replay(recorded: &Path, out: &Path, config: AppConfig) -> Result<Replay> {
    replay_with(recorded, out, config, false)
}

/// Width of the phone's live analysis frames (Pixel 7a: 360x640), at which
/// [`replay_with`] re-detects pages.
const LIVE_ANALYSIS_WIDTH: u32 = 360;

/// [`replay`], optionally with page regions chosen anew by the live analyzer.
///
/// With `redetect`, each still's regions come from the current live analyzer
/// (on the still downscaled to the phone's analysis size) instead of those
/// recorded with it: what the app would capture now.
///
/// # Errors
///
/// * as [`replay`]
pub fn replay_with(
    recorded: &Path,
    out: &Path,
    config: AppConfig,
    redetect: bool,
) -> Result<Replay> {
    let mut stills: Vec<(u64, PathBuf)> = std::fs::read_dir(recorded)?
        .filter_map(std::result::Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let trigger = name
                .strip_prefix("still-")?
                .strip_suffix(".jpg")?
                .parse()
                .ok()?;
            Some((trigger, entry.path()))
        })
        .collect();
    stills.sort_unstable();
    if stills.is_empty() {
        return Err(CoreError::InvalidArgument(format!(
            "no still-<n>.jpg in {}",
            recorded.display()
        )));
    }
    let diagnostics = out.join("diagnostics");
    let app = App::open(AppConfig {
        storage_dir: out.join("library"),
        ..config
    })?;
    app.set_diagnostics_dir(Some(diagnostics.clone()));
    let title = recorded.file_name().map_or_else(
        || "replay".into(),
        |name| name.to_string_lossy().into_owned(),
    );
    let book = app.create_book(&format!("replay of {title}"), None)?;
    let session = app.start_scan(book.id)?;
    for (trigger, path) in &stills {
        let jpeg = std::fs::read(path)?;
        let request = recorded.join(format!("request-{trigger}.json"));
        // Stills without a recorded request (e.g. manual captures in old
        // recordings) are detected on the still itself.
        let regions = if redetect {
            let still = bocr_vision::decode_image(&jpeg)?;
            let small = bocr_vision::downscale(&still, LIVE_ANALYSIS_WIDTH);
            bocr_vision::FrameAnalyzer::default()
                .analyze(&small, 0)
                .regions
                .into_iter()
                .map(|region| (region.side, region.quad))
                .collect()
        } else {
            match std::fs::read(&request) {
                Ok(json) => {
                    serde_json::from_slice::<RequestRecord>(&json)
                        .map_err(|error| {
                            CoreError::InvalidArgument(format!("{}: {error}", request.display()))
                        })?
                        .regions
                }
                Err(_) => Vec::new(),
            }
        };
        let started = now_ms();
        loop {
            match session.submit_recorded(*trigger, &jpeg, regions.clone()) {
                Ok(()) => break,
                // Busy: the pipeline holds a few stills; wait for OCR to catch up.
                Err(CoreError::Session(message))
                    if message.contains("slow down") && now_ms() - started < BUSY_LIMIT_MS =>
                {
                    std::thread::sleep(Duration::from_millis(200));
                }
                Err(error) => return Err(error),
            }
        }
    }
    session.finish_and_wait();
    let session_dir = diagnostics.join(format!("session-{}", session.id()));
    Ok(Replay {
        session_dir,
        stills: stills.len(),
    })
}
