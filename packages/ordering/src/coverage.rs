//! Per-page coverage for the live scan view: which parts of a page are still
//! unread, in the frame of the page's most recent shot.

use bocr_ocr_models::MarginPosition;
use bocr_ordering_models::{FusedLine, NormRect, Observation, PageCoverage, PageRegion, PageSlot};

use crate::completeness::{COMPLETE_ENOUGH, Completeness};
use crate::geometry::{Frame, Sight};
use crate::text::ratio;

/// Sample rows per fused line of the coverage grid (see [`page_coverage`]).
pub const COVERAGE_ROWS_PER_LINE: usize = 4;

/// Sample columns across the text column of the coverage grid.
pub const COVERAGE_COLUMNS: usize = 16;

/// Lines above the first and below the last fused line that the grid also
/// samples (text hidden under a hand there in every shot).
const MARGIN_LINES: f32 = 1.5;

/// Positions (fused-line units beyond the first or last line) where a shot
/// must show the page's margin, inside its page image and not under a hand,
/// for that end of the page to count as seen (see [`ends_seen`]).
const END_MARGIN: [f32; 2] = [0.9, 1.4];

/// Whether the top and the bottom of a page were seen by `shots` (the shots
/// its `lines` were fused from): for each end, some shot read the line at
/// that end (first or last) and showed what lies beyond it — the page
/// number in that margin, a running head (top), or the margin itself:
/// [`END_MARGIN`] lines beyond the line, across the text column, inside
/// its page image and not occluded.
#[must_use]
pub fn ends_seen(lines: &[FusedLine], shots: &[&Observation]) -> (bool, bool) {
    let (Some(first), Some(last)) = (lines.first(), lines.last()) else {
        return (false, false);
    };
    let reads = |line: &FusedLine, shot: &Observation| {
        line.readings.iter().any(|r| r.observation == shot.id)
    };
    let number_at = |shot: &Observation, position: MarginPosition| {
        shot.printed_number
            .as_ref()
            .is_some_and(|number| number.position == position)
    };
    let margin = |shot: &Observation, u: f32, sign: f32| {
        Frame::new(shot, lines).is_some_and(|frame| {
            END_MARGIN.iter().all(|offset| {
                [0.2, 0.5, 0.8]
                    .iter()
                    .all(|&v| frame.sight(sign.mul_add(*offset, u), v) == Sight::Seen)
            })
        })
    };
    let last_u = ratio(lines.len() - 1, 1);
    let top = shots.iter().any(|shot| {
        reads(first, shot)
            && (shot.header_text.is_some()
                || number_at(shot, MarginPosition::Header)
                || margin(shot, 0.0, -1.0))
    });
    let bottom = shots.iter().any(|shot| {
        reads(last, shot) && (number_at(shot, MarginPosition::Footer) || margin(shot, last_u, 1.0))
    });
    (top, bottom)
}

/// A rectangle in the page's common `(u, v)` coordinates (fused-line units
/// down, text-column fraction across; see [`crate::geometry`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Area {
    u0: f32,
    u1: f32,
    v0: f32,
    v1: f32,
}

/// What of `page` is still unread, for the live scan view.
///
/// `observations` must contain the page's members (any superset, any order,
/// e.g. the input of [`crate::solve`]); `completeness` is the page's entry
/// of [`crate::completeness`] (`None` when unknown). Every member's lines
/// are placed relative to the fused lines through
/// [`FusedLine::readings`](bocr_ordering_models::FusedLine::readings), so
/// the result is in the frame of [`PageCoverage::reference`], the member
/// with the highest capture sequence number (the shot whose framing
/// matches the live view).
///
/// [`PageCoverage::missing`] holds, in the reference shot's page image
/// normalized by its `page_size`:
///
/// * the part of every fused line still cut at its start or end (from the
///   text column's edge to where the readings of it end) — a line hidden
///   under a hand or the frame edge in every shot;
/// * the band of every suspect fused line that fewer than [`SEEN_SHOTS`]
///   shots saw unobstructed (read uncut, its place inside their page image
///   and not under a hand) — another shot may read it; one that enough
///   shots saw clearly and still could not read is listed in
///   [`PageCoverage::unreadable_lines`] instead (re-shooting will not help);
/// * places inside the text column, between one line above the first fused
///   line and one below the last, that every shot either hid under an
///   occluded area (at least one) or did not show — text no shot saw,
///   including whole lines missing from every shot. Places no shot hid are
///   off the page or blank, never missing.
///
/// `missing` means "no shot has seen this part clearly"; the shading never
/// marks what was seen. [`PageCoverage::done`] is true when the page has
/// lines, nothing is missing (so no line is cut, and every suspect line is
/// seen but unreadable) and the page is complete: its top and bottom were seen
/// ([`PageSlot::top_seen`](bocr_ordering_models::PageSlot::top_seen),
/// `bottom_seen`), else its completeness estimate, when known, is at least
/// [`COMPLETE_ENOUGH`]. `missing` can
/// be empty while the page is not done (completeness too low: where the
/// rest is cannot be told), and is empty when no member has a known page
/// size or the reference shot read none of the page's lines.
///
/// Cost: a grid of [`COVERAGE_ROWS_PER_LINE`] rows per fused line by
/// [`COVERAGE_COLUMNS`] columns, each sampled once per member shot.
#[must_use]
pub fn page_coverage(
    page: &PageSlot,
    observations: &[Observation],
    completeness: Option<&Completeness>,
) -> PageCoverage {
    let members: Vec<&Observation> = page
        .members
        .iter()
        .filter_map(|id| observations.iter().find(|o| o.id == *id))
        .collect();
    let reference = members
        .iter()
        .max_by_key(|o| (o.seq, o.id))
        .map_or(page.key, |o| o.id);
    // Both ends seen: nothing lies above or below the fused lines, whatever
    // the line-count estimate says (chapter openers, short pages).
    let complete = (page.top_seen && page.bottom_seen)
        || completeness.is_none_or(|c| c.fraction >= COMPLETE_ENOUGH);
    let frames: Vec<Frame<'_>> = members
        .iter()
        .filter_map(|observation| Frame::new(observation, &page.lines))
        .collect();
    // Suspect lines enough shots saw unobstructed: re-shooting will not
    // read them better, so they are reported, not shaded.
    let unreadable_lines: Vec<u32> = page
        .lines
        .iter()
        .enumerate()
        .filter(|(index, line)| {
            line.suspect && seen_unobstructed(*index, line, &members, &frames) >= SEEN_SHOTS
        })
        .map(|(index, _)| u32::try_from(index).unwrap_or(u32::MAX))
        .collect();
    let unseen: Vec<bool> = page
        .lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            line.suspect
                && unreadable_lines
                    .binary_search(&u32::try_from(index).unwrap_or(u32::MAX))
                    .is_err()
        })
        .collect();
    let mut areas = line_areas(&page.lines, &frames, &unseen);
    areas.extend(hidden_areas(page.lines.len(), &frames));
    let areas = merge_areas(areas);
    let missing = frames
        .iter()
        .find(|frame| frame.observation.id == reference)
        .map(|frame| {
            let mut rects: Vec<NormRect> = areas
                .iter()
                .filter_map(|area| project(frame, area))
                .collect();
            rects.sort_by(|a, b| a.y0.total_cmp(&b.y0).then(a.x0.total_cmp(&b.x0)));
            rects
        })
        .unwrap_or_default();
    // Done when nothing is unseen: no hidden text, no cut line, no suspect
    // line a further shot could read better. Lines seen but unreadable do
    // not block it (`unreadable_lines`).
    let done = !page.lines.is_empty() && complete && areas.is_empty();
    log::debug!(
        "ordering.coverage page={} reference={reference} done={done} missing={}",
        page.key,
        missing.len()
    );
    PageCoverage {
        done,
        reference,
        where_missing: regions(&missing),
        missing,
        unreadable_lines,
    }
}

/// Shots that must have seen a suspect line unobstructed for it to count
/// as seen but unreadable (see [`PageCoverage::unreadable_lines`]).
pub const SEEN_SHOTS: usize = 2;

/// Distinct shots that read fused line `index` uncut (neither end hidden by
/// a hand or the frame) with its place inside their page image and not
/// under a hand (shots of unknown page size: uncut suffices).
fn seen_unobstructed(
    index: usize,
    line: &FusedLine,
    members: &[&Observation],
    frames: &[Frame<'_>],
) -> usize {
    let u = ratio(index, 1);
    let mut shots: Vec<i64> = line
        .readings
        .iter()
        .filter(|reading| {
            let Some(shot) = members.iter().find(|o| o.id == reading.observation) else {
                return false;
            };
            let Some(read) = usize::try_from(reading.line)
                .ok()
                .and_then(|i| shot.body.get(i))
            else {
                return false;
            };
            if read.cut_start || read.cut_end {
                return false;
            }
            frames
                .iter()
                .find(|frame| frame.observation.id == shot.id)
                .is_none_or(|frame| {
                    [0.1, 0.5, 0.9]
                        .iter()
                        .all(|&v| frame.sight(u, v) == Sight::Seen)
                })
        })
        .map(|reading| reading.observation)
        .collect();
    shots.sort_unstable();
    shots.dedup();
    shots.len()
}

/// Areas of fused lines not seen clearly: the unseen start or end of cut
/// lines, and whole suspect lines not yet seen unobstructed often enough
/// (`unseen`, per line).
fn line_areas(lines: &[FusedLine], frames: &[Frame<'_>], unseen: &[bool]) -> Vec<Area> {
    let mut out = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let u = ratio(index, 1);
        let (u0, u1) = (u - 0.5, u + 0.5);
        if unseen.get(index).copied().unwrap_or(false) {
            out.push(Area {
                u0,
                u1,
                v0: 0.0,
                v1: 1.0,
            });
            continue;
        }
        if !line.cut_start && !line.cut_end {
            continue;
        }
        // Where the readings of the line start and end in the text column.
        let (mut start, mut end) = (f32::INFINITY, f32::NEG_INFINITY);
        for reading in &line.readings {
            let Some(frame) = frames
                .iter()
                .find(|frame| frame.observation.id == reading.observation)
            else {
                continue;
            };
            let Some(read) = usize::try_from(reading.line)
                .ok()
                .and_then(|i| frame.observation.body.get(i))
            else {
                continue;
            };
            start = start.min(frame.v_at(pixel(read.bbox.left)));
            end = end.max(frame.v_at(pixel(read.bbox.right)));
        }
        if line.cut_start {
            let v1 = if start.is_finite() {
                start.clamp(0.0, 1.0)
            } else {
                1.0
            };
            out.push(Area {
                u0,
                u1,
                v0: 0.0,
                v1: v1.max(0.05),
            });
        }
        if line.cut_end {
            let v0 = if end.is_finite() {
                end.clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.push(Area {
                u0,
                u1,
                v0: v0.min(0.95),
                v1: 1.0,
            });
        }
    }
    out
}

/// A pixel coordinate as `f32`.
#[allow(clippy::cast_precision_loss)] // Image coordinates are far below 2^24.
const fn pixel(value: i32) -> f32 {
    value as f32
}

/// Areas of the text column (from [`MARGIN_LINES`] above the first fused
/// line to as far below the last) that no shot saw and at least one hid
/// under an occluded area, merged from grid cells into rectangles.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)] // Small grid sizes.
fn hidden_areas(lines: usize, frames: &[Frame<'_>]) -> Vec<Area> {
    if lines == 0 || frames.iter().all(|f| f.observation.occluded.is_empty()) {
        return Vec::new();
    }
    let step = 1.0 / COVERAGE_ROWS_PER_LINE as f32;
    let top = -MARGIN_LINES;
    let rows = (2.0f32.mul_add(MARGIN_LINES, lines as f32 - 1.0) / step).ceil() as usize;
    let width = 1.0 / COVERAGE_COLUMNS as f32;
    let mut out: Vec<Area> = Vec::new();
    // Runs of the previous row, extended downwards while they repeat.
    let mut open: Vec<Area> = Vec::new();
    for row in 0..rows {
        let u0 = (row as f32).mul_add(step, top);
        let u = 0.5f32.mul_add(step, u0);
        let mut runs: Vec<(f32, f32)> = Vec::new();
        for column in 0..COVERAGE_COLUMNS {
            let v = (column as f32 + 0.5) * width;
            let mut hidden = false;
            let mut seen = false;
            for frame in frames {
                match frame.sight(u, v) {
                    Sight::Seen => {
                        seen = true;
                        break;
                    }
                    Sight::Occluded => hidden = true,
                    Sight::Outside => {}
                }
            }
            if hidden && !seen {
                let v0 = column as f32 * width;
                match runs.last_mut() {
                    Some(run) if (run.1 - v0).abs() < 1e-4 => run.1 = v0 + width,
                    _ => runs.push((v0, v0 + width)),
                }
            }
        }
        let mut next = Vec::with_capacity(runs.len());
        for (v0, v1) in runs {
            if let Some(position) = open
                .iter()
                .position(|a| (a.v0 - v0).abs() < 1e-4 && (a.v1 - v1).abs() < 1e-4)
            {
                let mut area = open.swap_remove(position);
                area.u1 = u0 + step;
                next.push(area);
            } else {
                next.push(Area {
                    u0,
                    u1: u0 + step,
                    v0,
                    v1,
                });
            }
        }
        out.append(&mut open);
        open = next;
    }
    out.append(&mut open);
    out
}

/// Merges areas of the same horizontal extent that touch or overlap
/// vertically (consecutive suspect lines, a hidden block and the cut lines
/// beside it).
fn merge_areas(mut areas: Vec<Area>) -> Vec<Area> {
    const EPSILON: f32 = 1e-3;
    areas.sort_by(|a, b| {
        a.v0.total_cmp(&b.v0)
            .then(a.v1.total_cmp(&b.v1))
            .then(a.u0.total_cmp(&b.u0))
    });
    let mut out: Vec<Area> = Vec::with_capacity(areas.len());
    for area in areas {
        match out.last_mut() {
            Some(last)
                if (last.v0 - area.v0).abs() < EPSILON
                    && (last.v1 - area.v1).abs() < EPSILON
                    && area.u0 <= last.u1 + EPSILON =>
            {
                last.u1 = last.u1.max(area.u1);
            }
            _ => out.push(area),
        }
    }
    out
}

/// `area` in `frame`'s page image, normalized by its size and clipped to
/// it; `None` when nothing of it is inside.
fn project(frame: &Frame<'_>, area: &Area) -> Option<NormRect> {
    let (width, height) = frame.size();
    let rect = NormRect {
        x0: (frame.x_at(area.v0) / width).clamp(0.0, 1.0),
        y0: (frame.y_at(area.u0) / height).clamp(0.0, 1.0),
        x1: (frame.x_at(area.v1) / width).clamp(0.0, 1.0),
        y1: (frame.y_at(area.u1) / height).clamp(0.0, 1.0),
    };
    (rect.width() > 0.0 && rect.height() > 0.0).then_some(rect)
}

/// Coarse regions of `missing`, most area first: rectangles spanning most of
/// the width are top, bottom or middle bands; others are left or right by
/// their center (middle third: top, bottom or middle by their center).
fn regions(missing: &[NormRect]) -> Vec<PageRegion> {
    let mut area: Vec<(PageRegion, f32)> = Vec::new();
    for rect in missing {
        let (x, y) = (
            f32::midpoint(rect.x0, rect.x1),
            f32::midpoint(rect.y0, rect.y1),
        );
        let vertical = if y < 1.0 / 3.0 {
            PageRegion::Top
        } else if y > 2.0 / 3.0 {
            PageRegion::Bottom
        } else {
            PageRegion::Middle
        };
        let region = if rect.width() >= 0.6 {
            vertical
        } else if x < 1.0 / 3.0 {
            PageRegion::Left
        } else if x > 2.0 / 3.0 {
            PageRegion::Right
        } else {
            vertical
        };
        match area.iter_mut().find(|(r, _)| *r == region) {
            Some(entry) => entry.1 += rect.area(),
            None => area.push((region, rect.area())),
        }
    }
    area.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    area.into_iter().map(|(region, _)| region).collect()
}
