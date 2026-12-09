//! Synthetic-scene tests for detection, metrics, hints, fingerprints and still processing.

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

mod support;

use bocr_vision::models::{CaptureHint, FrameAnalysis, GrayImage, PageSide, Quad};
use bocr_vision::{
    AnalyzerConfig, FrameAnalyzer, ProcessConfig, decode_image, detect_pages, encode_jpeg, hamming,
    process_still,
};
use support::{SINGLE_QUAD, SPREAD_QUAD, Scene, scaled, shifted, single_page, spread};

const W: u32 = 1280;
const H: u32 = 720;
const X_HEIGHT: f32 = 0.013;

fn analyze(frame: &GrayImage) -> FrameAnalysis {
    FrameAnalyzer::new(AnalyzerConfig::default()).analyze(frame, 0)
}

fn clean_single() -> Scene {
    Scene::new(W, H, vec![single_page(1, SINGLE_QUAD, X_HEIGHT)])
}

fn clean_spread() -> Scene {
    Scene::new(W, H, vec![spread(10, SPREAD_QUAD, X_HEIGHT)])
}

fn hints(frame: &GrayImage) -> Vec<CaptureHint> {
    let analysis = analyze(frame);
    assert_eq!(analysis.regions.len(), 1, "{analysis:#?}");
    analysis.regions[0].hints.clone()
}

fn assert_quad_near(quad: &Quad, expected: [(f32, f32); 4], tolerance: f32) {
    for (corner, (ex, ey)) in quad.corners.iter().zip(expected) {
        let (nx, ny) = (ex / W as f32, ey / H as f32);
        assert!(
            (corner.x - nx).abs() <= tolerance && (corner.y - ny).abs() <= tolerance,
            "corner {corner:?} expected ({nx:.3}, {ny:.3}) in {quad:?}"
        );
    }
}

#[test]
fn clean_single_page_is_detected_and_capturable() {
    let frame = clean_single().render();
    let analysis = analyze(&frame);
    assert!(!analysis.is_spread);
    assert_eq!(analysis.regions.len(), 1);
    let region = &analysis.regions[0];
    assert_eq!(region.side, PageSide::Single);
    assert_quad_near(&region.quad, SINGLE_QUAD, 0.015);
    assert!(region.hints.is_empty(), "{region:#?}");
    assert!(region.metrics.text_density > 0.3, "{region:#?}");
    let still_height = region.metrics.text_height_px * 4000.0 / W as f32;
    assert!(still_height >= 18.0, "{region:#?}");
}

#[test]
fn clean_scenes_raise_no_hints_across_layouts() {
    let tilted = [(400.0, 90.0), (820.0, 40.0), (880.0, 640.0), (450.0, 690.0)];
    for seed in 20..26 {
        for (quad, is_spread) in [(SINGLE_QUAD, false), (tilted, false), (SPREAD_QUAD, true)] {
            let page = if is_spread {
                spread(seed, quad, X_HEIGHT)
            } else {
                single_page(seed, quad, X_HEIGHT)
            };
            let mut scene = Scene::new(W, H, vec![page]);
            scene.seed = seed;
            let analysis = analyze(&scene.render());
            assert_eq!(analysis.is_spread, is_spread, "seed {seed}: {analysis:#?}");
            for region in &analysis.regions {
                assert!(region.hints.is_empty(), "seed {seed}: {region:#?}");
            }
            if !is_spread {
                assert_quad_near(&analysis.regions[0].quad, quad, 0.015);
            }
        }
    }
}

#[test]
fn spread_is_split_at_the_gutter() {
    let frame = clean_spread().render();
    let analysis = analyze(&frame);
    assert!(analysis.is_spread, "{analysis:#?}");
    let sides: Vec<PageSide> = analysis.regions.iter().map(|r| r.side).collect();
    assert_eq!(sides, vec![PageSide::Left, PageSide::Right]);
    let (left, right) = (&analysis.regions[0], &analysis.regions[1]);
    let gutter_top = ((150.0 + 1130.0) / 2.0) / W as f32;
    let gutter_bottom = ((120.0 + 1160.0) / 2.0) / W as f32;
    assert!(
        (left.quad.corners[1].x - gutter_top).abs() < 0.02,
        "{left:#?}"
    );
    assert!(
        (left.quad.corners[2].x - gutter_bottom).abs() < 0.02,
        "{left:#?}"
    );
    assert_eq!(left.quad.corners[1], right.quad.corners[0]);
    assert_eq!(left.quad.corners[2], right.quad.corners[3]);
    assert_quad_near(
        &Quad {
            corners: [
                left.quad.corners[0],
                right.quad.corners[1],
                right.quad.corners[2],
                left.quad.corners[3],
            ],
        },
        SPREAD_QUAD,
        0.015,
    );
    for region in &analysis.regions {
        assert!(region.hints.is_empty(), "{region:#?}");
    }
    assert!(hamming(left.fingerprint, right.fingerprint) > 8);
}

#[test]
fn detect_pages_matches_analyzer() {
    let detection = detect_pages(&clean_spread().render());
    assert!(detection.is_spread);
    assert_eq!(detection.regions.len(), 2);
    let single = detect_pages(&clean_single().render());
    assert!(!single.is_spread);
    assert_eq!(single.regions.len(), 1);
}

#[test]
fn blur_asks_to_hold_still() {
    let mut scene = clean_single();
    scene.blur = 5;
    assert!(hints(&scene.render()).contains(&CaptureHint::HoldStill));
}

#[test]
fn motion_asks_to_hold_still() {
    let mut analyzer = FrameAnalyzer::new(AnalyzerConfig::default());
    let first = analyzer.analyze(&clean_single().render(), 0);
    assert!(first.regions[0].hints.is_empty());
    let moved = Scene::new(
        W,
        H,
        vec![single_page(1, shifted(SINGLE_QUAD, 14.0, 6.0), X_HEIGHT)],
    );
    let second = analyzer.analyze(&moved.render(), 66);
    assert!((second.shift_x - 14.0).abs() < 2.0, "{second:#?}");
    assert!((second.shift_y - 6.0).abs() < 2.0, "{second:#?}");
    assert!(second.regions[0].hints.contains(&CaptureHint::HoldStill));
    analyzer.reset();
    let third = analyzer.analyze(&moved.render(), 133);
    assert!(third.regions[0].metrics.motion.abs() < f32::EPSILON);
}

#[test]
fn glare_is_reported() {
    let mut scene = clean_single();
    scene.glare = Some((640.0, 330.0, 55.0));
    let hints = hints(&scene.render());
    assert!(hints.contains(&CaptureHint::ReduceGlare), "{hints:?}");
}

#[test]
fn cut_off_page_asks_to_move_back() {
    let scene = Scene::new(
        W,
        H,
        vec![single_page(1, shifted(SINGLE_QUAD, 0.0, -80.0), X_HEIGHT)],
    );
    let analysis = analyze(&scene.render());
    let region = &analysis.regions[0];
    assert!(region.metrics.clipped, "{region:#?}");
    assert!(region.hints.contains(&CaptureHint::MoveBack));
}

#[test]
fn tiny_text_asks_to_move_closer() {
    let scene = Scene::new(W, H, vec![single_page(1, SINGLE_QUAD, 0.0045)]);
    let hints = hints(&scene.render());
    assert!(hints.contains(&CaptureHint::MoveCloser), "{hints:?}");
    assert!(!hints.contains(&CaptureHint::MoveBack), "{hints:?}");
}

#[test]
fn hand_over_page_is_occlusion() {
    let mut scene = clean_single();
    scene.occluder = Some((660.0, 700.0, 120.0, 170.0));
    let hints = hints(&scene.render());
    assert!(hints.contains(&CaptureHint::Occluded), "{hints:?}");
}

#[test]
fn dark_scene_is_too_dark() {
    let mut scene = clean_single();
    scene.exposure = 0.28;
    let hints = hints(&scene.render());
    assert!(hints.contains(&CaptureHint::TooDark), "{hints:?}");
}

#[test]
fn page_filling_the_frame_uses_the_text_block() {
    let quad = [
        (-40.0, -10.0),
        (1320.0, -10.0),
        (1320.0, 730.0),
        (-40.0, 730.0),
    ];
    let scene = Scene::new(W, H, vec![single_page(3, quad, 0.02)]);
    let analysis = analyze(&scene.render());
    assert_eq!(analysis.regions.len(), 1, "{analysis:#?}");
    let region = &analysis.regions[0];
    assert!(!region.metrics.clipped, "{region:#?}");
    assert!(
        region.quad.area() > 0.4 && region.quad.area() < 0.95,
        "{region:#?}"
    );
}

#[test]
fn fingerprint_is_stable_for_the_same_page_and_differs_across_pages() {
    let base = analyze(&clean_single().render()).regions[0].fingerprint;
    let mut moved = Scene::new(
        W,
        H,
        vec![single_page(1, shifted(SINGLE_QUAD, 9.0, -6.0), X_HEIGHT)],
    );
    moved.seed = 99;
    moved.noise = 6;
    let same = analyze(&moved.render()).regions[0].fingerprint;
    let mut distances = Vec::new();
    for seed in 2..8 {
        let other = Scene::new(W, H, vec![single_page(seed * 17, SINGLE_QUAD, X_HEIGHT)]);
        distances.push(hamming(
            base,
            analyze(&other.render()).regions[0].fingerprint,
        ));
    }
    let same_distance = hamming(base, same);
    let min_other = *distances.iter().min().expect("distances");
    assert!(same_distance <= 8, "same page distance {same_distance}");
    assert!(
        min_other >= same_distance + 6,
        "same {same_distance}, others {distances:?}"
    );
}

fn still_scene() -> (Scene, [(f32, f32); 4]) {
    let quad = scaled(SINGLE_QUAD, 2.0);
    let mut scene = Scene::new(2 * W, 2 * H, vec![single_page(5, quad, X_HEIGHT)]);
    scene.noise = 4;
    (scene, quad)
}

fn assert_upright_page(page: &bocr_vision::models::ProcessedPage) {
    let (w, h) = (page.gray.width as f32, page.gray.height as f32);
    // Quad is ~ 820 x 1200 px.
    assert!((1100.0..1300.0).contains(&h), "{page:?}");
    assert!((w / h - 0.68).abs() < 0.06, "{page:?}");
    assert_eq!(
        (page.ocr_input.width, page.ocr_input.height),
        (page.gray.width, page.gray.height)
    );
    assert!(page.skew_degrees.abs() < 1.5, "{}", page.skew_degrees);
    assert!(
        (160..190).contains(&page.estimated_ppi),
        "{}",
        page.estimated_ppi
    );
    // Text lines are horizontal: row darkness varies much more than column darkness.
    let ocr = &page.ocr_input;
    let (ow, oh) = (ocr.width as usize, ocr.height as usize);
    let rows: Vec<f32> = ocr
        .data
        .chunks_exact(ow)
        .map(|r| r.iter().map(|&v| f32::from(255 - v)).sum::<f32>() / ow as f32)
        .collect();
    let cols: Vec<f32> = (0..ow)
        .map(|x| {
            (0..oh)
                .map(|y| f32::from(255 - ocr.data[y * ow + x]))
                .sum::<f32>()
                / oh as f32
        })
        .collect();
    let variance = |v: &[f32]| {
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / v.len() as f32
    };
    let (vr, vc) = (variance(&rows), variance(&cols));
    assert!(vr > 2.0 * vc, "rows {vr} vs cols {vc}");
    assert!(page.metrics.text_height_px > 10.0, "{:?}", page.metrics);
}

#[test]
fn process_still_rectifies_detected_and_given_regions() {
    let (scene, quad) = still_scene();
    let still = scene.render();
    let given = [(
        PageSide::Single,
        Quad {
            corners: quad.map(|(x, y)| bocr_vision::models::Point {
                x: x / (2 * W) as f32,
                y: y / (2 * H) as f32,
            }),
        },
    )];
    let binarized = ProcessConfig {
        binarize: true,
        ..ProcessConfig::default()
    };
    let pages = process_still(&still, &given, &binarized).expect("process");
    assert_eq!(pages.len(), 1);
    assert_upright_page(&pages[0]);
    let binary = pages[0]
        .ocr_input
        .data
        .iter()
        .filter(|&&v| v == 0 || v == 255)
        .count();
    assert_eq!(binary, pages[0].ocr_input.data.len());

    let config = ProcessConfig {
        dewarp: false,
        binarize: false,
        ..ProcessConfig::default()
    };
    let auto = process_still(&still, &[], &config).expect("process");
    assert_eq!(auto.len(), 1);
    assert_upright_page(&auto[0]);
    assert!(!auto[0].dewarped);
}

#[test]
fn gray_and_ocr_input_share_geometry() {
    let (scene, _) = still_scene();
    let still = scene.render();
    for (dewarp, binarize) in [(true, true), (true, false), (false, true)] {
        let config = ProcessConfig {
            dewarp,
            binarize,
            ..ProcessConfig::default()
        };
        for page in process_still(&still, &[], &config).expect("process") {
            assert_eq!(
                (page.gray.width, page.gray.height),
                (page.ocr_input.width, page.ocr_input.height),
                "dewarp={dewarp} binarize={binarize}"
            );
        }
    }
}

#[test]
fn degenerate_region_is_an_error() {
    let still = GrayImage::filled(100, 100, 200);
    let tiny = Quad {
        corners: [Default::default(); 4],
    };
    assert!(
        process_still(
            &still,
            &[(PageSide::Single, tiny)],
            &ProcessConfig::default()
        )
        .is_err()
    );
}

#[test]
fn jpeg_round_trip() {
    let frame = clean_single().render();
    let bytes = encode_jpeg(&frame, 88).expect("encode");
    let decoded = decode_image(&bytes).expect("decode");
    assert_eq!((decoded.width, decoded.height), (frame.width, frame.height));
    let diff: u64 = frame
        .data
        .iter()
        .zip(&decoded.data)
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    assert!((diff as f32 / frame.data.len() as f32) < 4.0);
    assert!(decode_image(b"not an image").is_err());
}

#[test]
#[ignore = "timing smoke test; run with --release -- --ignored --nocapture"]
fn analyze_timing_1280x720() {
    let frames = [clean_spread().render(), clean_single().render()];
    let mut analyzer = FrameAnalyzer::new(AnalyzerConfig::default());
    for frame in &frames {
        analyzer.analyze(frame, 0);
    }
    let runs = 60;
    let start = std::time::Instant::now();
    for i in 0..runs {
        analyzer.analyze(&frames[i % 2], i as u64);
    }
    let per_frame = start.elapsed().as_secs_f64() * 1000.0 / runs as f64;
    println!("analyze() 1280x720: {per_frame:.2} ms/frame");
    assert!(per_frame < 100.0);
}

#[test]
#[ignore = "prints metrics of every synthetic scene for threshold calibration"]
fn print_scene_metrics() {
    let mut scenes: Vec<(&str, Scene)> =
        vec![("clean", clean_single()), ("spread", clean_spread())];
    for blur in [1, 2, 3, 4] {
        let mut s = clean_single();
        s.blur = blur;
        scenes.push(("blur", s));
    }
    let mut glare = clean_single();
    glare.glare = Some((640.0, 330.0, 55.0));
    scenes.push(("glare", glare));
    scenes.push((
        "tiny",
        Scene::new(W, H, vec![single_page(1, SINGLE_QUAD, 0.0045)]),
    ));
    let mut hand = clean_single();
    hand.occluder = Some((660.0, 700.0, 120.0, 170.0));
    scenes.push(("hand", hand));
    for (name, scene) in scenes {
        let analysis = analyze(&scene.render());
        for r in &analysis.regions {
            println!(
                "{name}: {:?} {:?} {:?} fp={:016x}",
                r.side, r.metrics, r.hints, r.fingerprint
            );
        }
    }
}

#[test]
#[ignore = "prints frame-to-frame motion of small handheld shifts for threshold calibration"]
fn print_jitter_motion() {
    let base = clean_single().render();
    for (dx, dy) in [
        (0.0, 0.0),
        (1.0, 0.0),
        (2.0, 1.0),
        (3.0, 2.0),
        (5.0, 3.0),
        (10.0, 5.0),
        (25.0, 10.0),
    ] {
        let mut analyzer = FrameAnalyzer::default();
        analyzer.analyze(&base, 0);
        let moved = Scene::new(
            W,
            H,
            vec![single_page(1, shifted(SINGLE_QUAD, dx, dy), X_HEIGHT)],
        );
        let analysis = analyzer.analyze(&moved.render(), 33);
        println!(
            "shift ({dx},{dy}) px: global {:.2} region {:.2} estimated ({:.2},{:.2}) change {:.2}",
            analysis.global_motion,
            analysis.regions.first().map_or(0.0, |r| r.metrics.motion),
            analysis.shift_x,
            analysis.shift_y,
            analysis.change
        );
    }
}
