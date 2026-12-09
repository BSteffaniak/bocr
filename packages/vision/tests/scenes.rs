//! Synthetic-scene tests for detection, metrics, hints, fingerprints and still processing.

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

mod support;

use bocr_vision::models::{CaptureHint, FrameAnalysis, GrayImage, PageSide, Quad};
use bocr_vision::{
    AnalyzerConfig, FrameAnalyzer, ProcessConfig, check_edges, cut_text_lines, decode_image,
    detect_pages, downscale, encode_jpeg, hamming, process_still,
};
use support::{
    Finger, PORTRAIT, PORTRAIT_PAGE, SINGLE_QUAD, SPREAD_QUAD, Scene, neighbour, scaled, shifted,
    single_page, spread,
};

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
fn blur_asks_to_hold_still_only_when_gross() {
    // Sharpness on real previews depends on text size and zoom far more than on focus, so
    // moderate blur is no reason to hold still (motion is measured separately) ...
    for blur in [2, 4, 5] {
        let mut scene = clean_single();
        scene.blur = blur;
        let hints = hints(&scene.render());
        assert!(
            !hints.contains(&CaptureHint::HoldStill),
            "blur {blur}: {hints:?}"
        );
    }
    // ... gross blur below `min_sharpness` is.
    let mut scene = clean_single();
    scene.blur = 5;
    let config = AnalyzerConfig {
        min_sharpness: 1000.0,
        ..AnalyzerConfig::default()
    };
    let analysis = FrameAnalyzer::new(config).analyze(&scene.render(), 0);
    assert!(analysis.regions[0].hints.contains(&CaptureHint::HoldStill));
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
    // The top text lines run off the frame (the text starts 8% down the page).
    let scene = Scene::new(
        W,
        H,
        vec![single_page(1, shifted(SINGLE_QUAD, 0.0, -120.0), X_HEIGHT)],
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

/// A portrait shot of `main` with part of the neighbouring page visible on one side.
fn neighbour_scene(main: [(f32, f32); 4], seed: u64, left: bool, blank: bool) -> Scene {
    let mut page = single_page(seed, main, 0.011);
    let other = neighbour(&mut page, seed + 100, left, blank, 0.011);
    let mut scene = Scene::new(PORTRAIT.0, PORTRAIT.1, vec![other, page]);
    scene.seed = seed;
    scene
}

/// Gutter-side x of a region (normalized): its left edge when the neighbour is on the left.
fn gutter_x(quad: &Quad, left: bool) -> (f32, f32) {
    let [tl, tr, br, bl] = quad.corners;
    if left { (tl.x, bl.x) } else { (tr.x, br.x) }
}

fn assert_gutter(quad: &Quad, main: [(f32, f32); 4], left: bool, what: &str) {
    let w = PORTRAIT.0 as f32;
    let (top, bottom) = gutter_x(quad, left);
    let (et, eb) = if left {
        (main[0].0 / w, main[3].0 / w)
    } else {
        (main[1].0 / w, main[2].0 / w)
    };
    assert!(
        (top - et).abs() <= 0.02 && (bottom - eb).abs() <= 0.02,
        "{what}: gutter ({top:.3}, {bottom:.3}) expected ({et:.3}, {eb:.3}): {quad:?}"
    );
}

#[test]
fn partial_neighbour_page_is_cut_off_and_dropped() {
    for (left, blank) in [(true, false), (false, false), (true, true), (false, true)] {
        for seed in [30, 31] {
            let what = format!("left={left} blank={blank} seed={seed}");
            let frame = neighbour_scene(PORTRAIT_PAGE, seed, left, blank).render();
            let analysis = analyze(&frame);
            assert!(!analysis.is_spread, "{what}: {analysis:#?}");
            assert_eq!(analysis.regions.len(), 1, "{what}: {analysis:#?}");
            let region = &analysis.regions[0];
            assert_eq!(region.side, PageSide::Single, "{what}");
            assert_gutter(&region.quad, PORTRAIT_PAGE, left, &what);
            assert!(!region.metrics.clipped, "{what}: {region:#?}");
            assert!(region.hints.is_empty(), "{what}: {region:#?}");
            let detection = detect_pages(&frame);
            assert_eq!(detection.regions.len(), 1, "{what}: {detection:?}");
            assert_gutter(&detection.regions[0].1, PORTRAIT_PAGE, left, &what);
        }
    }
}

#[test]
fn neighbour_strip_with_a_third_of_its_text_is_dropped() {
    // 40% of the previous page is visible: its line ends are a strip of a few words per line,
    // which reads as garbage; only the framed page is a region.
    let main = [
        (160.0, 300.0),
        (560.0, 306.0),
        (570.0, 860.0),
        (150.0, 854.0),
    ];
    let frame = neighbour_scene(main, 41, true, false).render();
    let analysis = analyze(&frame);
    assert!(!analysis.is_spread, "{analysis:#?}");
    assert_eq!(analysis.regions.len(), 1, "{analysis:#?}");
    assert_gutter(&analysis.regions[0].quad, main, true, "main region");
    let detection = detect_pages(&frame);
    assert!(!detection.is_spread, "{detection:?}");
}

#[test]
fn region_cutting_the_first_letters_is_moved_into_the_gutter_gap() {
    // A region whose gutter side runs through the first letters of every line (the preview it
    // was chosen on moved a little before the still): the still is cut in the gap instead.
    let frame = neighbour_scene(PORTRAIT_PAGE, 33, true, false).render();
    let [tl, tr, br, bl] = PORTRAIT_PAGE;
    let inside =
        |a: (f32, f32), b: (f32, f32)| (a.0 + (b.0 - a.0) * 0.115, a.1 + (b.1 - a.1) * 0.115);
    let cutting = [inside(tl, tr), tr, br, inside(bl, br)];
    let region = given_region(cutting, PORTRAIT.0, PORTRAIT.1);
    let (before, _) = cut_text_lines(&frame, &region[0].1);
    assert!(before >= 10, "the test region must cut letters: {before}");
    let config = ProcessConfig {
        dewarp: false,
        ..ProcessConfig::default()
    };
    let pages = process_still(&frame, &region, &config).expect("process");
    let quad = pages[0].quad;
    let (after, _) = cut_text_lines(&frame, &quad);
    assert_eq!(after, 0, "{quad:?}");
    // The side lies in the gutter gap: left of the main text (u = 0.1), right of the
    // neighbour's text (ending 0.1 of a page left of the gutter).
    let w = PORTRAIT.0 as f32;
    let width = (tr.0 - tl.0) / w;
    for (corner, gutter) in [(quad.corners[0], tl.0 / w), (quad.corners[3], bl.0 / w)] {
        assert!(
            corner.x < gutter + 0.09 * width && corner.x > gutter - 0.09 * width,
            "{quad:?}"
        );
    }
    // A margin of paper is kept beyond the text (OCR counts lines touching the border as cut).
    let [left, _] = check_edges(&frame, &quad);
    assert!(left.clearance.is_some_and(|c| c >= 0.015), "{left:?}");
    // The live analyzer never cuts letters at the gutter either.
    let analysis = analyze(&frame);
    assert_eq!(cut_text_lines(&frame, &analysis.regions[0].quad), (0, 0));
    for check in check_edges(&frame, &analysis.regions[0].quad) {
        assert!(check.clearance.is_some_and(|c| c >= 0.015), "{check:?}");
    }
}

#[test]
fn region_reaching_past_the_gutter_is_cut_back_before_the_facing_text() {
    // A region whose gutter side lies past the gutter, over the facing page's last words of
    // each line: the still is cut back in the gutter gap, without the facing page's ink.
    let frame = neighbour_scene(PORTRAIT_PAGE, 34, true, false).render();
    let [tl, tr, br, bl] = PORTRAIT_PAGE;
    let past = |a: (f32, f32), b: (f32, f32)| (a.0 - (b.0 - a.0) * 0.12, a.1);
    let leaking = [past(tl, tr), tr, br, past(bl, br)];
    let region = given_region(leaking, PORTRAIT.0, PORTRAIT.1);
    let [before, _] = check_edges(&frame, &region[0].1);
    assert!(
        before.neighbour_ink,
        "the test region must hold facing text: {before:?}"
    );
    let config = ProcessConfig {
        dewarp: false,
        ..ProcessConfig::default()
    };
    let quad = process_still(&frame, &region, &config).expect("process")[0].quad;
    let [after, _] = check_edges(&frame, &quad);
    assert!(
        !after.neighbour_ink && after.cut_lines == 0,
        "{after:?} {quad:?}"
    );
    assert!(after.clearance.is_some_and(|c| c >= 0.015), "{after:?}");
}

#[test]
fn wide_neighbour_page_with_text_is_kept_as_its_own_region() {
    // The framed page sits right of centre; half of the previous page shows on the left.
    let main = [
        (330.0, 300.0),
        (690.0, 306.0),
        (700.0, 860.0),
        (320.0, 854.0),
    ];
    let frame = neighbour_scene(main, 40, true, false).render();
    let analysis = analyze(&frame);
    assert!(analysis.is_spread, "{analysis:#?}");
    let sides: Vec<PageSide> = analysis.regions.iter().map(|r| r.side).collect();
    assert_eq!(sides, vec![PageSide::Left, PageSide::Right]);
    assert_gutter(&analysis.regions[1].quad, main, true, "right region");
    let detection = detect_pages(&frame);
    assert!(detection.is_spread, "{detection:?}");
}

fn page_point(quad: [(f32, f32); 4], (u, v): (f32, f32)) -> (f32, f32) {
    let [tl, tr, br, bl] = quad;
    let top = (tl.0 + (tr.0 - tl.0) * u, tl.1 + (tr.1 - tl.1) * u);
    let bottom = (bl.0 + (br.0 - bl.0) * u, bl.1 + (br.1 - bl.1) * u);
    (
        top.0 + (bottom.0 - top.0) * v,
        top.1 + (bottom.1 - top.1) * v,
    )
}

/// Two fingers entering a page from `side` ("left", "right", "bottom"), in page coordinates:
/// `(from, tip)` pairs.
fn finger_paths(side: &str) -> Vec<((f32, f32), (f32, f32))> {
    match side {
        "left" => vec![((-0.4, 0.30), (0.32, 0.33)), ((-0.4, 0.42), (0.28, 0.44))],
        "right" => vec![((1.4, 0.55), (0.62, 0.52)), ((1.4, 0.67), (0.66, 0.64))],
        _ => vec![((0.38, 1.4), (0.40, 0.70)), ((0.56, 1.4), (0.55, 0.74))],
    }
}

fn hand_scene(quad: [(f32, f32); 4], width: u32, height: u32, side: &str, tone: f32) -> Scene {
    let mut scene = Scene::new(width, height, vec![single_page(5, quad, X_HEIGHT)]);
    let page_width = quad[1].0 - quad[0].0;
    scene.fingers = finger_paths(side)
        .into_iter()
        .map(|(from, to)| Finger {
            from: page_point(quad, from),
            to: page_point(quad, to),
            radius: page_width * 0.05,
            tone,
        })
        .collect();
    scene
}

/// Light (close to the 212 paper) and dark fingers.
const FINGER_TONES: [f32; 3] = [196.0, 150.0, 95.0];

#[test]
fn fingers_on_the_page_raise_occluded() {
    // Portrait previews as the phone takes them (the page is ~400 analysis pixels wide).
    for side in ["left", "right", "bottom"] {
        for tone in FINGER_TONES {
            let frame = hand_scene(PORTRAIT_PAGE, PORTRAIT.0, PORTRAIT.1, side, tone).render();
            let analysis = analyze(&frame);
            let region = &analysis.regions[0];
            assert!(
                region.hints.contains(&CaptureHint::Occluded),
                "{side} tone {tone}: {region:#?}"
            );
        }
    }
}

fn covered(page: &bocr_vision::models::ProcessedPage, (u, v): (f32, f32)) -> bool {
    let (x, y) = (
        (u * page.gray.width as f32) as u32,
        (v * page.gray.height as f32) as u32,
    );
    page.occluded
        .iter()
        .any(|r| (r.left..r.right).contains(&x) && (r.top..r.bottom).contains(&y))
}

fn masked_fraction(page: &bocr_vision::models::ProcessedPage) -> f32 {
    let (w, h) = (page.gray.width as usize, page.gray.height as usize);
    let mut mask = vec![false; w * h];
    for r in &page.occluded {
        for y in r.top as usize..(r.bottom as usize).min(h) {
            mask[y * w + r.left as usize..y * w + (r.right as usize).min(w)].fill(true);
        }
    }
    mask.iter().filter(|&&m| m).count() as f32 / mask.len().max(1) as f32
}

fn given_region(quad: [(f32, f32); 4], width: u32, height: u32) -> [(PageSide, Quad); 1] {
    [(
        PageSide::Single,
        Quad {
            corners: quad.map(|(x, y)| bocr_vision::models::Point {
                x: x / width as f32,
                y: y / height as f32,
            }),
        },
    )]
}

#[test]
fn fingers_are_masked_in_processed_pages() {
    let quad = scaled(SINGLE_QUAD, 2.0);
    let config = ProcessConfig {
        dewarp: false,
        ..ProcessConfig::default()
    };
    for side in ["left", "right", "bottom"] {
        for tone in FINGER_TONES {
            let what = format!("{side} tone {tone}");
            let still = hand_scene(quad, 2 * W, 2 * H, side, tone).render();
            let pages =
                process_still(&still, &given_region(quad, 2 * W, 2 * H), &config).expect("process");
            let page = &pages[0];
            for (from, tip) in finger_paths(side) {
                // Tip and a point on the finger inside the page (on the side of the tip).
                let inner = (
                    tip.0 + (from.0 - tip.0) * 0.15,
                    tip.1 + (from.1 - tip.1) * 0.15,
                );
                for point in [tip, inner] {
                    let point = (point.0.clamp(0.0, 0.99), point.1.clamp(0.0, 0.99));
                    assert!(
                        covered(page, point),
                        "{what}: {point:?} not masked: {:?}",
                        page.occluded
                    );
                }
            }
            // Two fingers cover ~6% of the page; the boxes may be generous, not wild.
            let fraction = masked_fraction(page);
            assert!(fraction < 0.25, "{what}: {:.1}% masked", fraction * 100.0);
            assert!(page.metrics.occlusion > 0.03, "{what}: {:?}", page.metrics);
        }
    }
}

#[test]
fn clean_pages_and_paragraph_gaps_are_not_masked() {
    let config = ProcessConfig {
        dewarp: false,
        ..ProcessConfig::default()
    };
    for seed in 20..26 {
        let quad = scaled(SINGLE_QUAD, 2.0);
        let mut scene = Scene::new(2 * W, 2 * H, vec![single_page(seed, quad, X_HEIGHT)]);
        scene.seed = seed;
        scene.noise = 4;
        let pages = process_still(&scene.render(), &[], &config).expect("process");
        for page in pages {
            assert!(page.occluded.is_empty(), "seed {seed}: {:?}", page.occluded);
            assert!(page.metrics.occlusion.abs() < f32::EPSILON, "seed {seed}");
        }
    }
    // Both pages of a spread: the gutter shading is no occluder.
    let quad = scaled(SPREAD_QUAD, 2.0);
    let still = Scene::new(2 * W, 2 * H, vec![spread(10, quad, X_HEIGHT)]).render();
    for page in process_still(&still, &[], &config).expect("process") {
        assert!(
            page.occluded.is_empty(),
            "{:?} {:?}",
            page.side,
            page.occluded
        );
    }
}

#[test]
fn gutter_shading_and_dark_margins_are_not_occluders() {
    // Deep spine shading reaching over the line starts, on either side, with a strip of the
    // (blank) neighbouring page included in the region as the old analyzer cut it.
    let config = ProcessConfig {
        dewarp: false,
        ..ProcessConfig::default()
    };
    for (left, depth, width) in [(true, 0.45, 0.12), (false, 0.45, 0.12), (true, 0.6, 0.2)] {
        let what = format!("left={left} depth={depth} width={width}");
        let quad = scaled(SINGLE_QUAD, 2.0);
        let mut page = single_page(7, quad, X_HEIGHT);
        let mut other = neighbour(&mut page, 8, left, true, X_HEIGHT);
        let edge = if left { 0.0 } else { 1.0 };
        page.gutter = Some((edge, depth, width));
        other.gutter = Some((1.0 - edge, depth, width));
        let still = Scene::new(2 * W, 2 * H, vec![other, page]).render();
        // The page plus 12% of the neighbour, as one region.
        let [tl, tr, br, bl] = quad;
        let strip = (tr.0 - tl.0) * 0.12;
        let wide = if left {
            [(tl.0 - strip, tl.1), tr, br, (bl.0 - strip, bl.1)]
        } else {
            [tl, (tr.0 + strip, tr.1), (br.0 + strip, br.1), bl]
        };
        for region in [quad, wide] {
            let pages = process_still(&still, &given_region(region, 2 * W, 2 * H), &config)
                .expect("process");
            assert!(
                pages[0].occluded.is_empty(),
                "{what}: {:?}",
                pages[0].occluded
            );
            assert!(
                pages[0].metrics.occlusion < 0.01,
                "{what}: {:?}",
                pages[0].metrics
            );
        }
        let frame = downscale(&still, W);
        for region in analyze(&frame).regions {
            assert!(
                !region.hints.contains(&CaptureHint::Occluded),
                "{what}: {region:#?}"
            );
        }
    }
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
    // Portrait previews with a neighbouring page and a hand (the common real shot).
    let mut portrait = neighbour_scene(PORTRAIT_PAGE, 30, true, false);
    portrait.fingers = vec![Finger {
        from: (300.0, 1400.0),
        to: (320.0, 800.0),
        radius: 30.0,
        tone: 190.0,
    }];
    let frame = portrait.render();
    analyzer.reset();
    let start = std::time::Instant::now();
    for i in 0..runs {
        analyzer.analyze(&frame, i as u64);
    }
    let per_frame = start.elapsed().as_secs_f64() * 1000.0 / runs as f64;
    println!("analyze() 720x1280 portrait: {per_frame:.2} ms/frame");
    assert!(per_frame < 100.0);
}

#[test]
#[ignore = "prints metrics of every synthetic scene for threshold calibration"]
fn print_scene_metrics() {
    let mut scenes: Vec<(&str, Scene)> =
        vec![("clean", clean_single()), ("spread", clean_spread())];
    for blur in [1, 2, 3, 4, 6, 12] {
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
