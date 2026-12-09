//! Regression tests on a real recorded session (Pixel 7a photos of a paperback).
//!
//! The fixtures are copyrighted and not in the repository: the tests are ignored and skip when
//! `fixtures/recorded/marriage-family-life/session-1` is absent. Run with
//! `cargo test --release -p bocr_vision --test recorded -- --ignored --nocapture`.
//!
//! In every shot the user framed one page; the neighbouring page is partly visible at one side
//! (blank in the Introduction shots 1-8, with text in the others) and hands rest on the page in
//! shots 10-13, 16 and 18. In shots 1, 2, 14, 15, 19 and 20 fingers only touch the neighbouring
//! page or the table, never the framed page (checked on every photo). Shot 9 is a
//! motion-blurred frame of the desk and only has to not break anything. Expected gutter
//! positions were read off the photos.

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::path::{Path, PathBuf};

use bocr_vision::models::{CaptureHint, GrayImage, PageSide, Point, ProcessedPage, Quad};
use bocr_vision::{
    FrameAnalyzer, ProcessConfig, decode_image, detect_pages, downscale, process_still,
};

/// Which side of the framed page the neighbouring page (and so the gutter) lies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gutter {
    Left,
    Right,
}

struct Shot {
    id: u32,
    gutter: Gutter,
    /// Gutter x (fraction of the still width) where it meets the page's top and bottom edge.
    top: f32,
    bottom: f32,
    /// Points (fractions of the rectified page) under a hand, which must be masked.
    hand: &'static [(f32, f32)],
}

const SHOTS: &[Shot] = &[
    shot(1, Gutter::Left, 0.165, 0.150, &[]),
    shot(2, Gutter::Left, 0.160, 0.125, &[]),
    shot(3, Gutter::Left, 0.145, 0.125, &[]),
    shot(4, Gutter::Left, 0.150, 0.120, &[]),
    shot(5, Gutter::Left, 0.180, 0.135, &[]),
    shot(6, Gutter::Left, 0.190, 0.165, &[]),
    shot(7, Gutter::Left, 0.180, 0.155, &[]),
    shot(8, Gutter::Left, 0.190, 0.165, &[]),
    shot(
        10,
        Gutter::Right,
        0.950,
        0.975,
        &[(0.55, 0.88), (0.35, 0.95)],
    ),
    shot(11, Gutter::Right, 0.855, 0.880, &[(0.40, 0.92)]),
    shot(12, Gutter::Right, 0.850, 0.880, &[(0.10, 0.50)]),
    shot(13, Gutter::Right, 0.825, 0.850, &[(0.20, 0.20)]),
    shot(14, Gutter::Left, 0.155, 0.135, &[]),
    shot(15, Gutter::Left, 0.165, 0.140, &[]),
    shot(
        16,
        Gutter::Right,
        0.835,
        0.875,
        &[(0.17, 0.75), (0.30, 0.55)],
    ),
    shot(
        18,
        Gutter::Right,
        0.845,
        0.895,
        &[(0.20, 0.15), (0.30, 0.25)],
    ),
    shot(19, Gutter::Left, 0.160, 0.165, &[]),
    shot(20, Gutter::Left, 0.185, 0.175, &[]),
];

const fn shot(id: u32, gutter: Gutter, top: f32, bottom: f32, hand: &'static [(f32, f32)]) -> Shot {
    Shot {
        id,
        gutter,
        top,
        bottom,
        hand,
    }
}

/// Allowed gutter error, as a fraction of the still width (~1% of a page is margin).
const TOLERANCE: f32 = 0.025;

fn session() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/recorded/marriage-family-life/session-1");
    if dir.is_dir() {
        Some(dir)
    } else {
        eprintln!("skipping: {} is absent", dir.display());
        None
    }
}

fn still(dir: &Path, id: u32) -> GrayImage {
    let bytes = std::fs::read(dir.join(format!("still-{id}.jpg"))).expect("read still");
    decode_image(&bytes).expect("decode still")
}

/// The live preview of a still: same field of view at 720x1280.
fn preview(still: &GrayImage) -> GrayImage {
    downscale(still, 720)
}

/// Gutter-side edge of the main region at its top and bottom corner.
fn gutter_edge(quad: &Quad, gutter: Gutter) -> (f32, f32) {
    let [tl, tr, br, bl] = quad.corners;
    match gutter {
        Gutter::Left => (tl.x, bl.x),
        Gutter::Right => (tr.x, br.x),
    }
}

fn assert_main_region(what: &str, shot: &Shot, regions: &[(PageSide, Quad)]) {
    assert_eq!(regions.len(), 1, "still-{} {what}: {regions:?}", shot.id);
    let (side, quad) = &regions[0];
    assert_eq!(*side, PageSide::Single, "still-{} {what}", shot.id);
    let (top, bottom) = gutter_edge(quad, shot.gutter);
    println!(
        "still-{} {what}: gutter {:?} top {top:.3} (expected {:.3}) bottom {bottom:.3} \
         (expected {:.3})",
        shot.id, shot.gutter, shot.top, shot.bottom
    );
    assert!(
        (top - shot.top).abs() <= TOLERANCE && (bottom - shot.bottom).abs() <= TOLERANCE,
        "still-{} {what}: gutter edge ({top:.3}, {bottom:.3}), expected ({:.3}, {:.3}): {quad:?}",
        shot.id,
        shot.top,
        shot.bottom
    );
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn neighbour_page_is_cut_off_at_the_gutter() {
    let Some(dir) = session() else {
        return;
    };
    for shot in SHOTS {
        let still = still(&dir, shot.id);
        let detection = detect_pages(&still);
        assert!(!detection.is_spread, "still-{}: {detection:?}", shot.id);
        assert_main_region("detect_pages", shot, &detection.regions);

        let frame = preview(&still);
        let start = std::time::Instant::now();
        let analysis = FrameAnalyzer::default().analyze(&frame, 0);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        assert!(!analysis.is_spread, "still-{}: {analysis:#?}", shot.id);
        let regions: Vec<(PageSide, Quad)> =
            analysis.regions.iter().map(|r| (r.side, r.quad)).collect();
        assert_main_region("analyze", shot, &regions);
        let region = &analysis.regions[0];
        println!(
            "still-{} analyze: {elapsed:.1} ms clipped={} occlusion={:.3} hints={:?}",
            shot.id, region.metrics.clipped, region.metrics.occlusion, region.hints
        );
        // All text of the framed page is in the frame in every shot.
        assert!(!region.metrics.clipped, "still-{}: {region:#?}", shot.id);
        assert!(
            !region.hints.contains(&CaptureHint::MoveBack),
            "still-{}",
            shot.id
        );
        let hand = !shot.hand.is_empty();
        assert_eq!(
            region.hints.contains(&CaptureHint::Occluded),
            hand,
            "still-{}: {region:#?}",
            shot.id
        );
    }
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn blurred_desk_shot_does_not_break_detection() {
    let Some(dir) = session() else {
        return;
    };
    let still = still(&dir, 9);
    let detection = detect_pages(&still);
    assert!(!detection.regions.is_empty());
    let analysis = FrameAnalyzer::default().analyze(&preview(&still), 0);
    assert!(!analysis.regions.is_empty());
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn text_running_off_the_frame_is_clipped() {
    let Some(dir) = session() else {
        return;
    };
    // The top 55% of still-14: the bottom half of page 7's text runs off the frame.
    let full = still(&dir, 14);
    let rows = (full.height as f32 * 0.55) as usize;
    let width = full.width as usize;
    let crop = GrayImage::new(full.width, rows as u32, full.data[..rows * width].to_vec());
    let frame = downscale(&crop, 720);
    let analysis = FrameAnalyzer::default().analyze(&frame, 0);
    let region = &analysis.regions[0];
    assert!(region.metrics.clipped, "{region:#?}");
    assert!(region.hints.contains(&CaptureHint::MoveBack), "{region:#?}");
}

/// The regions the old live analyzer sent with each still (`request-N.json`): one quad spanning
/// the framed page and the visible strip of its neighbour, as the replay pipeline uses them.
fn recorded_request(dir: &Path, id: u32) -> Vec<(PageSide, Quad)> {
    let text =
        std::fs::read_to_string(dir.join(format!("request-{id}.json"))).expect("read request");
    let numbers: Vec<f32> = text
        .split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | 'e')))
        .filter_map(|token| token.parse().ok())
        .collect();
    let corners = &numbers[numbers.len() - 8..];
    let quad = Quad {
        corners: [0, 1, 2, 3].map(|k| Point {
            x: corners[2 * k],
            y: corners[2 * k + 1],
        }),
    };
    vec![(PageSide::Single, quad)]
}

/// The gutter position as a fraction of a region's width (mean of top and bottom).
fn gutter_in_region(quad: &Quad, shot: &Shot) -> f32 {
    let [tl, tr, br, bl] = quad.corners;
    let left = f32::midpoint(tl.x, bl.x);
    let right = f32::midpoint(tr.x, br.x);
    (f32::midpoint(shot.top, shot.bottom) - left) / (right - left).max(1e-3)
}

fn covered(page: &ProcessedPage, (u, v): (f32, f32)) -> bool {
    let (x, y) = (
        (u * page.gray.width as f32) as u32,
        (v * page.gray.height as f32) as u32,
    );
    page.occluded
        .iter()
        .any(|r| (r.left..r.right).contains(&x) && (r.top..r.bottom).contains(&y))
}

fn masked_fraction(page: &ProcessedPage) -> f32 {
    let (w, h) = (page.gray.width as usize, page.gray.height as usize);
    let mut mask = vec![false; w * h];
    for r in &page.occluded {
        for y in r.top as usize..(r.bottom as usize).min(h) {
            mask[y * w + r.left as usize..y * w + (r.right as usize).min(w)].fill(true);
        }
    }
    mask.iter().filter(|&&m| m).count() as f32 / mask.len().max(1) as f32
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn hands_are_masked_and_clean_pages_are_not() {
    let Some(dir) = session() else {
        return;
    };
    let config = ProcessConfig {
        dewarp: false,
        ..ProcessConfig::default()
    };
    for shot in SHOTS {
        let pages = process_still(&still(&dir, shot.id), &[], &config).expect("process");
        assert_eq!(pages.len(), 1, "still-{}", shot.id);
        let page = &pages[0];
        let fraction = masked_fraction(page);
        println!(
            "still-{}: {} occluded boxes, {:.1}% of the page masked, clipped={}",
            shot.id,
            page.occluded.len(),
            fraction * 100.0,
            page.metrics.clipped
        );
        assert!(!page.metrics.clipped, "still-{}", shot.id);
        if shot.hand.is_empty() {
            assert!(
                page.occluded.is_empty(),
                "still-{}: false positives {:?}",
                shot.id,
                page.occluded
            );
        }
        for &point in shot.hand {
            assert!(
                covered(page, point),
                "still-{}: hand at {point:?} not masked: {:?}",
                shot.id,
                page.occluded
            );
        }
    }
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn shading_along_the_gutter_is_not_masked_in_recorded_regions() {
    // The replay path: the recorded (wide) regions include the gutter, its shading and part
    // of the neighbouring page; only hands on the framed page may be masked.
    let Some(dir) = session() else {
        return;
    };
    for shot in SHOTS {
        let regions = recorded_request(&dir, shot.id);
        let pages = process_still(&still(&dir, shot.id), &regions, &ProcessConfig::default())
            .expect("process");
        let page = &pages[0];
        println!(
            "still-{} recorded region: {} occluded boxes, {:.1}% of the page masked, \
             occlusion={:.3}",
            shot.id,
            page.occluded.len(),
            masked_fraction(page) * 100.0,
            page.metrics.occlusion
        );
        if shot.hand.is_empty() {
            // Fingers on the neighbouring page (inside these wide regions, e.g. shot 20) may
            // be masked; nothing on the framed page may.
            let gutter = gutter_in_region(&regions[0].1, shot);
            let width = page.gray.width as f32;
            for rect in &page.occluded {
                let on_neighbour = match shot.gutter {
                    Gutter::Left => rect.right as f32 / width <= gutter + 0.02,
                    Gutter::Right => rect.left as f32 / width >= gutter - 0.02,
                };
                assert!(
                    on_neighbour,
                    "still-{}: box {rect:?} on the framed page (gutter at {gutter:.3})",
                    shot.id
                );
            }
            assert!(page.metrics.occlusion < 0.05, "still-{}", shot.id);
        } else {
            assert!(
                page.metrics.occlusion > 0.05 && masked_fraction(page) > 0.08,
                "still-{}: hand not masked: {:?}",
                shot.id,
                page.occluded
            );
        }
    }
}
