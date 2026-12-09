//! OCR accuracy evaluation on simulated phone photos of book pages (real vision + Tesseract).
//!
//! Renders pages of known text, photographs them with phone-like degradations, runs
//! `bocr_vision::process_still` and the OCR pool, and prints word/character error rates per
//! degradation and pipeline variant, plus garble-detector precision/recall per line.
//!
//! ```sh
//! cargo test -p bocr_ocr --release --test eval -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Two tests: `ocr_accuracy_on_simulated_photos` (single shots, ~1 min) and
//! `multi_shot_fusion_on_simulated_photos` (2-3 shots per page fused by `bocr_ordering`).
//!
//! Degradations include hands (`hand *`: synthetic fingers in light and dark skin tones;
//! their true boxes are passed as `ReadOptions::occluded`, as vision will, and truth is the
//! text not under them) and a strip of the neighbouring page inside the page outline
//! (`neighbour*`). After the WER columns each row lists the junk words per variant: body
//! words that are no word of the page (finger-edge glyphs, neighbour text).
//!
//! Environment:
//! * `BOCR_EVAL_VARIANTS=baseline,new,...` selects pipeline variants (default
//!   `baseline,new`; `all` runs every one). `baseline` is the old pipeline (Sauvola-binarized
//!   input, page-height ppi, automatic layout); `new` is the defaults (with occluder boxes);
//!   the others isolate one change each (`gray`, `oracle-ppi`, `gray-xh`, `gray-xh-up`,
//!   `gray-auto`, `gray-col`, `gray-block`, `gray-col-up`, `bin-col`, `new-blind`: no
//!   occluder boxes, `new-nocol`: no column split, `new-flat`: no straightening of
//!   fragmented readings, `new-auto`: automatic layout).
//! * `BOCR_EVAL_LANGUAGE=eng_fast` reads with that model from the Android tessdata
//!   directory instead of the embedded `eng`
//! * `BOCR_EVAL_FILTER=crop` only runs degradations whose name contains the text
//! * `BOCR_EVAL_PAGES=2` pages per degradation
//! * `BOCR_EVAL_DUMP=1` prints every OCR line with its truth CER and suspect flag
//! * `BOCR_EVAL_THREADS=12` concurrent pages

// Evaluation harness: pixel/float math on small images and plain index loops mirroring the
// formulas; the casts are exact at these sizes and the long test reads top to bottom.
#![allow(
    clippy::needless_range_loop,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::suboptimal_flops,
    clippy::many_single_char_names,
    clippy::missing_panics_doc
)]

mod eval_support;

use std::sync::Mutex;
use std::time::Instant;

use bocr_ocr::testing::SyntheticPage;
use bocr_ocr::{OcrConfig, OcrPool, PageLayout, ReadOptions, assess_line};
use bocr_ocr_models::{OcrLine, PageReading};
use bocr_vision::models::{PageSide, ProcessedPage};
use bocr_vision::{ProcessConfig, process_still};
use eval_support::corpus::CORPUS;
use eval_support::photo::{
    Crop, Degradation, Finger, loose_truth, photograph, truth_lines, unhidden_segments,
    unhidden_truth, visible_truth,
};
use eval_support::score::{Errors, line_cer, page_errors};

/// A line whose CER against the truth exceeds this is garbled.
const GARBLED_CER: f32 = 0.15;
/// A line at or below this CER is clean.
const CLEAN_CER: f32 = 0.02;

fn degradations() -> Vec<Degradation> {
    let phone = Degradation::phone;
    vec![
        Degradation::clean("clean xh24", 24.0),
        Degradation::clean("clean xh14", 14.0),
        Degradation::clean("clean xh11", 11.0),
        Degradation::clean("clean xh40", 40.0),
        phone("phone xh20", 20.0),
        phone("phone xh14", 14.0),
        Degradation {
            tilt: 0.12,
            rotate: 4.0,
            ..phone("tilt", 20.0)
        },
        Degradation {
            curl: 0.04,
            ..phone("curl", 20.0)
        },
        Degradation {
            light: 0.85,
            ..phone("shadow", 20.0)
        },
        Degradation {
            blur: 1.8,
            ..phone("defocus", 22.0)
        },
        Degradation {
            motion: 5.0,
            ..phone("motion", 22.0)
        },
        Degradation {
            noise: 12.0,
            jpeg: Some(55),
            ..phone("noise+jpeg", 18.0)
        },
        Degradation {
            glare: 0.9,
            ..phone("glare", 20.0)
        },
        phone("tiny xh10", 10.0),
        Degradation {
            blur: 2.6,
            ..phone("defocus hard", 22.0)
        },
        Degradation {
            motion: 9.0,
            ..phone("motion hard", 22.0)
        },
        Degradation {
            curl: 0.05,
            ..phone("curl hard", 20.0)
        },
        Degradation {
            light: 1.0,
            noise: 10.0,
            ..phone("dark shadow", 18.0)
        },
        Degradation {
            blur: 1.4,
            noise: 10.0,
            jpeg: Some(60),
            light: 0.7,
            curl: 0.03,
            tilt: 0.08,
            rotate: 3.0,
            ..phone("bad handheld", 14.0)
        },
        Degradation {
            crop: Crop {
                v1: 0.55,
                ..Crop::FULL
            },
            ..phone("crop top", 24.0)
        },
        Degradation {
            crop: Crop {
                v0: 0.4,
                ..Crop::FULL
            },
            ..phone("crop bottom", 24.0)
        },
        Degradation {
            crop: Crop {
                u1: 0.62,
                ..Crop::FULL
            },
            ..phone("crop left", 24.0)
        },
        Degradation {
            crop: Crop {
                u0: 0.38,
                ..Crop::FULL
            },
            ..phone("crop right", 24.0)
        },
        Degradation {
            crop: Crop {
                u0: 0.05,
                v0: 0.3,
                u1: 0.95,
                v1: 0.62,
            },
            ..phone("zoom middle", 34.0)
        },
        Degradation {
            fingers: vec![
                Finger {
                    from: (-0.05, 0.33),
                    to: (0.32, 0.40),
                    radius: 0.32,
                    tone: 205.0,
                },
                Finger {
                    from: (-0.05, 0.47),
                    to: (0.27, 0.52),
                    radius: 0.3,
                    tone: 200.0,
                },
            ],
            ..phone("hand light", 20.0)
        },
        Degradation {
            fingers: vec![
                Finger {
                    from: (0.62, 1.05),
                    to: (0.55, 0.70),
                    radius: 0.33,
                    tone: 95.0,
                },
                Finger {
                    from: (0.88, 1.05),
                    to: (0.80, 0.78),
                    radius: 0.36,
                    tone: 85.0,
                },
            ],
            ..phone("hand dark", 20.0)
        },
        Degradation {
            fingers: vec![Finger {
                from: (1.05, 0.22),
                to: (0.66, 0.28),
                radius: 0.34,
                tone: 150.0,
            }],
            ..phone("hand side", 20.0)
        },
        Degradation {
            neighbour: 0.2,
            ..phone("neighbour", 20.0)
        },
        Degradation {
            quad_skew: (-0.012, 0.05),
            ..phone("keystone", 22.0)
        },
        Degradation {
            quad_skew: (-0.01, 0.04),
            curl: 0.04,
            ..phone("keystone curl", 22.0)
        },
        Degradation {
            neighbour: 0.3,
            curl: 0.03,
            ..phone("neighbour curl", 20.0)
        },
    ]
}

/// A pipeline variant: vision processing config plus how the OCR is called.
struct Variant {
    name: &'static str,
    process: ProcessConfig,
    read: fn(&OcrPool, &ProcessedPage, f32) -> PageReading,
}

fn variants() -> Vec<Variant> {
    let legacy = ProcessConfig {
        binarize: true,
        ..ProcessConfig::default()
    };
    vec![
        Variant {
            name: "baseline",
            process: legacy.clone(),
            read: |pool, page, _| {
                let ppi = (page.gray.height as f32 / 6.9).round() as u32;
                pool.full_read_with(&page.ocr_input, ppi, &page.metrics, &ReadOptions::legacy())
                    .expect("read")
            },
        },
        Variant {
            name: "oracle-ppi",
            process: legacy.clone(),
            read: |pool, page, ppi| {
                pool.full_read_with(
                    &page.ocr_input,
                    ppi.round() as u32,
                    &page.metrics,
                    &ReadOptions::legacy(),
                )
                .expect("read")
            },
        },
        Variant {
            name: "gray",
            process: ProcessConfig {
                binarize: false,
                ..ProcessConfig::default()
            },
            read: |pool, page, _| {
                let ppi = (page.gray.height as f32 / 6.9).round() as u32;
                pool.full_read_with(&page.ocr_input, ppi, &page.metrics, &ReadOptions::legacy())
                    .expect("read")
            },
        },
        Variant {
            name: "gray-xh",
            process: ProcessConfig {
                binarize: false,
                ..ProcessConfig::default()
            },
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions::default(),
                )
                .expect("read")
            },
        },
        Variant {
            name: "gray-xh-up",
            process: ProcessConfig {
                binarize: false,
                ..ProcessConfig::default()
            },
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        max_scale: 3.0,
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
        Variant {
            name: "gray-auto",
            process: ProcessConfig {
                binarize: false,
                ..ProcessConfig::default()
            },
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        layout: PageLayout::Auto,
                        max_scale: 1.0,
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
        Variant {
            name: "gray-col",
            process: ProcessConfig {
                binarize: false,
                ..ProcessConfig::default()
            },
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        layout: PageLayout::SingleColumn,
                        max_scale: 1.0,
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
        Variant {
            name: "gray-block",
            process: ProcessConfig {
                binarize: false,
                ..ProcessConfig::default()
            },
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        layout: PageLayout::SingleBlock,
                        max_scale: 1.0,
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
        Variant {
            name: "gray-col-up",
            process: ProcessConfig {
                binarize: false,
                ..ProcessConfig::default()
            },
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        layout: PageLayout::SingleColumn,
                        max_scale: 3.0,
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
        Variant {
            name: "bin-col",
            process: ProcessConfig {
                binarize: true,
                ..ProcessConfig::default()
            },
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions::default(),
                )
                .expect("read")
            },
        },
        Variant {
            name: "new",
            process: ProcessConfig::default(),
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        occluded: page.occluded.clone(),
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
        Variant {
            name: "new-blind",
            process: ProcessConfig::default(),
            read: |pool, page, _| {
                pool.full_read(&page.ocr_input, page.estimated_ppi, &page.metrics)
                    .expect("read")
            },
        },
        Variant {
            name: "new-nocol",
            process: ProcessConfig::default(),
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        occluded: page.occluded.clone(),
                        split_columns: false,
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
        Variant {
            name: "new-flat",
            process: ProcessConfig::default(),
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        occluded: page.occluded.clone(),
                        straighten: false,
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
        Variant {
            name: "new-auto",
            process: ProcessConfig::default(),
            read: |pool, page, _| {
                pool.full_read_with(
                    &page.ocr_input,
                    page.estimated_ppi,
                    &page.metrics,
                    &ReadOptions {
                        occluded: page.occluded.clone(),
                        layout: PageLayout::Auto,
                        ..ReadOptions::default()
                    },
                )
                .expect("read")
            },
        },
    ]
}

/// Pool configuration: the embedded `eng` model, or with `BOCR_EVAL_LANGUAGE=<language>`
/// that model from the Android tessdata directory (`eng_fast`, `eng`).
fn eval_config(workers: usize) -> OcrConfig {
    match std::env::var("BOCR_EVAL_LANGUAGE") {
        Ok(language) => OcrConfig {
            tessdata_dir: Some(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../apps/android/generated/assets/tessdata"),
            ),
            fast_language: "eng_fast".to_string(),
            best_language: language,
            workers,
        },
        Err(_) => OcrConfig {
            workers,
            ..OcrConfig::default()
        },
    }
}

struct Job {
    degradation: Degradation,
    page_seed: u64,
    variant: usize,
}

/// Outcome of one OCR line.
struct LineOutcome {
    cer: f32,
    suspect: bool,
    score: f32,
    text: String,
}

struct Outcome {
    degradation: &'static str,
    variant: usize,
    errors: Errors,
    lines: Vec<LineOutcome>,
    millis: u128,
    grade: String,
    /// Whether the page-curl model was applied.
    dewarped: bool,
    /// Truth lines no OCR line matches (CER > 0.5 against all).
    missing: Vec<String>,
    /// Body words that are no word of the page's text (junk: finger edges, the
    /// neighbouring page).
    junk: usize,
}

fn page_for(seed: u64) -> SyntheticPage {
    let start = (seed as usize * 7) % CORPUS.len();
    let body: Vec<&str> = (0..CORPUS.len())
        .map(|k| CORPUS[(start + k) % CORPUS.len()])
        .collect();
    let number = format!("{}", 37 + seed * 2);
    SyntheticPage::novel(300)
        .with_header("KESTREL BAY")
        .with_corner_number(&number)
        .with_body(&body)
}

fn run(pool: &OcrPool, job: &Job, variants: &[Variant]) -> Outcome {
    let variant = &variants[job.variant];
    let page = page_for(job.page_seed);
    let seed = job.page_seed * 1000 + job.degradation.name.len() as u64;
    let photo = photograph(&page, &job.degradation, seed);
    let all_truth = truth_lines(&photo.rendered);
    let fingers = &job.degradation.fingers;
    let (width_in, height_in) = (page.width_in, page.height_in);
    // Words touching a finger (or within a fifth of a body line of it) are not recoverable.
    let pad_in = page.body_pt / 72.0 * 0.2;
    let (strict, loose) = if fingers.is_empty() {
        (
            visible_truth(&all_truth, job.degradation.crop),
            loose_truth(&all_truth, job.degradation.crop),
        )
    } else {
        let visible = unhidden_truth(&all_truth, fingers, width_in, height_in, pad_in);
        (visible.clone(), visible)
    };
    let started = Instant::now();
    let mut processed = process_still(
        &photo.image,
        &[(PageSide::Single, photo.quad)],
        &variant.process,
    )
    .expect("process");
    let processed = &mut processed[0];
    // The occluder boxes vision would report: the fingers' true boxes on the page.
    let (w, h) = (processed.gray.width as f32, processed.gray.height as f32);
    processed.occluded = fingers
        .iter()
        .map(|finger| {
            let (l, t, r, b) = finger.bounds(width_in, height_in);
            bocr_vision::models::PixelRect {
                left: (l * w).floor() as u32,
                top: (t * h).floor() as u32,
                right: (r * w).ceil() as u32,
                bottom: (b * h).ceil() as u32,
            }
        })
        .collect();
    let processed = &*processed;
    if let Ok(dir) = std::env::var("BOCR_EVAL_SAVE") {
        let stem = format!(
            "{dir}/{}-{}-{}",
            job.degradation.name.replace(' ', "_"),
            job.page_seed,
            variant.name
        );
        for (suffix, image) in [
            ("photo", &photo.image),
            ("gray", &processed.gray),
            ("input", &processed.ocr_input),
        ] {
            let bytes = bocr_vision::encode_jpeg(image, 92).expect("encode");
            std::fs::write(format!("{stem}-{suffix}.jpg"), bytes).expect("save");
        }
    }
    // Resolution of the rectified page: its height covers the visible part of the page.
    let visible = job.degradation.crop.v1 - job.degradation.crop.v0;
    let rectified_ppi = processed.gray.height as f32 / (page.height_in * visible);
    let reading = (variant.read)(pool, processed, rectified_ppi);
    let millis = started.elapsed().as_millis();
    // Fragments of words cut by the frame edge are legitimate output; drop them.
    let crop = job.degradation.crop;
    let edge = (reading.ocr.width as f32 * 0.012) as i32;
    let right = reading.ocr.width as i32 - edge;
    let body: Vec<OcrLine> = reading
        .body()
        .map(|line| {
            let mut line = line.clone();
            line.words.retain(|word| {
                !((crop.u0 > 0.0 && word.bbox.left <= edge)
                    || (crop.u1 < 1.0 && word.bbox.right >= right))
            });
            line
        })
        .filter(|line| !line.words.is_empty())
        .collect();
    let texts: Vec<String> = body.iter().map(OcrLine::text).collect();
    // Lines at the crop edges count when they were read (either their full or their
    // edge-trimmed version); strict lines always count.
    let read = |t: &String| texts.iter().any(|o| eval_support::score::cer(t, o) < 0.3);
    let mut truth: Vec<String> = Vec::new();
    for line in &loose {
        match strict.iter().find(|s| line.contains(s.as_str())) {
            Some(inner) if !read(line) => truth.push(inner.clone()),
            Some(_) => truth.push(line.clone()),
            None if read(line) => truth.push(line.clone()),
            None => {}
        }
    }
    // Lines a hand splits are read as pieces: each visible run is a valid line.
    let segments = unhidden_segments(&all_truth, fingers, width_in, height_in, pad_in);
    let candidates: Vec<String> = strict
        .iter()
        .chain(&loose)
        .chain(if fingers.is_empty() {
            &[][..]
        } else {
            &segments[..]
        })
        .cloned()
        .collect();
    let errors = page_errors(&truth, &texts);
    let lines = body
        .iter()
        .map(|line| {
            let assessment = assess_line(line);
            LineOutcome {
                cer: line_cer(&candidates, &line.text()),
                suspect: assessment.suspect,
                score: assessment.score,
                text: line.text(),
            }
        })
        .collect();
    let missing = strict
        .iter()
        .filter(|t| texts.iter().all(|o| eval_support::score::cer(t, o) > 0.5))
        .cloned()
        .collect();
    let known: std::collections::BTreeSet<String> = all_truth
        .iter()
        .flatten()
        .map(|word| eval_support::score::normalize(&word.text))
        .collect();
    let junk = texts
        .iter()
        .flat_map(|line| line.split(' '))
        .filter(|word| !word.is_empty() && !known.contains(&eval_support::score::normalize(word)))
        .count();
    Outcome {
        degradation: job.degradation.name,
        variant: job.variant,
        errors,
        lines,
        millis,
        grade: format!("{:?}", reading.quality.grade),
        dewarped: processed.dewarped,
        missing,
        junk,
    }
}

#[derive(Default)]
struct Detection {
    garbled: usize,
    garbled_flagged: usize,
    clean: usize,
    clean_flagged: usize,
    middle: usize,
    middle_flagged: usize,
}

impl Detection {
    fn add(&mut self, line: &LineOutcome) {
        if line.cer > GARBLED_CER {
            self.garbled += 1;
            self.garbled_flagged += usize::from(line.suspect);
        } else if line.cer <= CLEAN_CER {
            self.clean += 1;
            self.clean_flagged += usize::from(line.suspect);
        } else {
            self.middle += 1;
            self.middle_flagged += usize::from(line.suspect);
        }
    }

    fn precision(&self) -> f32 {
        let flagged = self.garbled_flagged + self.clean_flagged + self.middle_flagged;
        (self.garbled_flagged + self.middle_flagged) as f32 / flagged.max(1) as f32
    }
}

fn pct(x: f32) -> String {
    format!("{:5.1}", 100.0 * x)
}

#[test]
#[ignore = "slow evaluation; run with --release -- --ignored --nocapture"]
fn ocr_accuracy_on_simulated_photos() {
    let env = |name: &str| std::env::var(name).ok();
    let selected: Option<Vec<String>> = match env("BOCR_EVAL_VARIANTS").as_deref() {
        Some("all") => None,
        Some(names) => Some(names.split(',').map(str::to_string).collect()),
        None => Some(vec!["baseline".to_string(), "new".to_string()]),
    };
    let filter = env("BOCR_EVAL_FILTER");
    let pages: u64 = env("BOCR_EVAL_PAGES")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let threads: usize = env("BOCR_EVAL_THREADS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let dump = env("BOCR_EVAL_DUMP").is_some();

    let all = variants();
    let chosen: Vec<usize> = (0..all.len())
        .filter(|i| {
            selected
                .as_ref()
                .is_none_or(|names| names.iter().any(|n| n == all[*i].name))
        })
        .collect();
    let degradations: Vec<Degradation> = degradations()
        .into_iter()
        .filter(|d| filter.as_ref().is_none_or(|f| d.name.contains(f.as_str())))
        .collect();
    let mut jobs = Vec::new();
    for degradation in &degradations {
        for page_seed in 0..pages {
            for &variant in &chosen {
                jobs.push(Job {
                    degradation: degradation.clone(),
                    page_seed,
                    variant,
                });
            }
        }
    }
    let pool = OcrPool::new(eval_config(threads)).expect("pool");
    let started = Instant::now();
    let queue = Mutex::new(jobs.into_iter().enumerate().collect::<Vec<_>>());
    let results = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let Some((index, job)) = queue.lock().unwrap().pop() else {
                        return;
                    };
                    let outcome = run(&pool, &job, &all);
                    results.lock().unwrap().push((index, outcome));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(index, _)| *index);
    let results: Vec<Outcome> = results.into_iter().map(|(_, o)| o).collect();

    if dump {
        for outcome in &results {
            println!(
                "== {} / {} grade={} dewarped={} wer={}",
                outcome.degradation,
                all[outcome.variant].name,
                outcome.grade,
                outcome.dewarped,
                pct(outcome.errors.wer())
            );
            for line in &outcome.lines {
                println!(
                    "  cer={} {} s={:.2} {}",
                    pct(line.cer),
                    if line.suspect { "SUS" } else { "   " },
                    line.score,
                    line.text
                );
            }
            for missing in &outcome.missing {
                println!("  MISSING {missing}");
            }
        }
    }

    println!(
        "\nWER% (CER%) per degradation, {} pages each, {:.0}s total\n",
        pages,
        started.elapsed().as_secs_f32()
    );
    print!("{:<14}", "degradation");
    for &v in &chosen {
        print!("| {:<16}", all[v].name);
    }
    println!();
    let mut totals = vec![Errors::default(); all.len()];
    let mut millis = vec![0_u128; all.len()];
    let mut detection: Vec<Detection> = (0..all.len()).map(|_| Detection::default()).collect();
    for degradation in &degradations {
        print!("{:<14}", degradation.name);
        for &v in &chosen {
            let mut errors = Errors::default();
            for outcome in results
                .iter()
                .filter(|o| o.variant == v && o.degradation == degradation.name)
            {
                errors.add(outcome.errors);
                totals[v].add(outcome.errors);
                millis[v] += outcome.millis;
                for line in &outcome.lines {
                    detection[v].add(line);
                }
            }
            print!("| {} ({})  ", pct(errors.wer()), pct(errors.cer()));
        }
        let junk: Vec<String> = chosen
            .iter()
            .map(|&v| {
                let junk: usize = results
                    .iter()
                    .filter(|o| o.variant == v && o.degradation == degradation.name)
                    .map(|o| o.junk)
                    .sum();
                junk.to_string()
            })
            .collect();
        println!("  junk words {}", junk.join("/"));
    }
    print!("{:<14}", "ALL");
    for &v in &chosen {
        print!("| {} ({})  ", pct(totals[v].wer()), pct(totals[v].cer()));
    }
    println!();
    print!("{:<14}", "ms/page");
    let page_count = (degradations.len() as u64 * pages).max(1);
    for &v in &chosen {
        print!("| {:<16}", millis[v] / u128::from(page_count));
    }
    println!(
        "\n\nGarble detection per line (garbled: CER > {GARBLED_CER}, clean: CER <= {CLEAN_CER})"
    );
    for &v in &chosen {
        let d = &detection[v];
        println!(
            "{:<12} garbled {:4} recall {}% | clean {:4} false-flag {}% | middle {:4} flagged {}% | precision {}%",
            all[v].name,
            d.garbled,
            pct(d.garbled_flagged as f32 / d.garbled.max(1) as f32),
            d.clean,
            pct(d.clean_flagged as f32 / d.clean.max(1) as f32),
            d.middle,
            pct(d.middle_flagged as f32 / d.middle.max(1) as f32),
            pct(d.precision()),
        );
    }
}

/// One shot of a multi-shot case.
struct Shot {
    degradation: Degradation,
    seed: u64,
}

fn read_shot(pool: &OcrPool, page: &SyntheticPage, shot: &Shot) -> (PageReading, Vec<String>) {
    let photo = photograph(page, &shot.degradation, shot.seed);
    let truth = visible_truth(&truth_lines(&photo.rendered), Crop::FULL);
    let processed = process_still(
        &photo.image,
        &[(PageSide::Single, photo.quad)],
        &ProcessConfig::default(),
    )
    .expect("process");
    let processed = &processed[0];
    let (w, h) = (processed.gray.width as f32, processed.gray.height as f32);
    let occluded = shot
        .degradation
        .fingers
        .iter()
        .map(|finger| {
            let (l, t, r, b) = finger.bounds(page.width_in, page.height_in);
            bocr_vision::models::PixelRect {
                left: (l * w).floor() as u32,
                top: (t * h).floor() as u32,
                right: (r * w).ceil() as u32,
                bottom: (b * h).ceil() as u32,
            }
        })
        .collect();
    let reading = pool
        .full_read_with(
            &processed.ocr_input,
            processed.estimated_ppi,
            &processed.metrics,
            &ReadOptions {
                occluded,
                ..ReadOptions::default()
            },
        )
        .expect("read");
    (reading, truth)
}

fn observation(id: i64, reading: &PageReading) -> bocr_ordering_models::Observation {
    bocr_ordering_models::Observation {
        id,
        seq: u64::try_from(id).unwrap(),
        session_id: 1,
        still_id: id,
        side: bocr_ordering_models::SpreadSide::Single,
        printed_number: reading.printed_number.clone(),
        header_text: reading.header_text.clone(),
        body: reading.body().cloned().collect(),
        quality_score: reading.quality.score,
        grade: reading.quality.grade,
        occluded: reading.occluded.clone(),
        page_size: (reading.ocr.width, reading.ocr.height),
        pipeline_version: 0,
    }
}

/// Multi-shot repair: several degraded shots of one page are fused by the ordering solver;
/// prints single-shot and fused WER, suspect lines and the "done" verdicts.
#[test]
#[ignore = "slow evaluation; run with --release -- --ignored --nocapture"]
fn multi_shot_fusion_on_simulated_photos() {
    let phone = Degradation::phone;
    let cases: Vec<(&str, Vec<Degradation>)> = vec![
        (
            "glare x3",
            vec![
                Degradation {
                    glare: 0.9,
                    ..phone("glare", 20.0)
                };
                3
            ],
        ),
        (
            "bad handheld x3",
            vec![
                Degradation {
                    blur: 1.4,
                    noise: 10.0,
                    jpeg: Some(60),
                    light: 0.7,
                    curl: 0.03,
                    tilt: 0.08,
                    rotate: 3.0,
                    ..phone("bad handheld", 14.0)
                };
                3
            ],
        ),
        (
            "motion hard x3",
            vec![
                Degradation {
                    motion: 9.0,
                    ..phone("motion hard", 22.0)
                };
                3
            ],
        ),
        (
            "curl hard x3",
            vec![
                Degradation {
                    curl: 0.05,
                    ..phone("curl hard", 20.0)
                };
                3
            ],
        ),
        (
            "glare + clean",
            vec![
                Degradation {
                    glare: 0.9,
                    ..phone("glare", 20.0)
                },
                phone("phone", 20.0),
            ],
        ),
        (
            "hand moved",
            vec![
                Degradation {
                    fingers: vec![Finger {
                        from: (-0.05, 0.33),
                        to: (0.45, 0.40),
                        radius: 0.32,
                        tone: 200.0,
                    }],
                    ..phone("hand left", 20.0)
                },
                Degradation {
                    fingers: vec![Finger {
                        from: (1.05, 0.6),
                        to: (0.5, 0.66),
                        radius: 0.34,
                        tone: 95.0,
                    }],
                    ..phone("hand right", 20.0)
                },
            ],
        ),
        (
            "motion + defocus",
            vec![
                Degradation {
                    motion: 9.0,
                    ..phone("motion hard", 22.0)
                },
                Degradation {
                    blur: 2.6,
                    ..phone("defocus hard", 22.0)
                },
            ],
        ),
    ];
    let pages: u64 = std::env::var("BOCR_EVAL_PAGES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let pool = OcrPool::new(eval_config(12)).expect("pool");
    struct Row {
        case: &'static str,
        single: Vec<(Errors, bool)>,
        fused: Errors,
        fused_suspect: u32,
        fused_lines: usize,
        fused_clean: bool,
    }
    let rows = Mutex::new(Vec::new());
    let jobs: Vec<(usize, u64)> = (0..cases.len())
        .flat_map(|c| (0..pages).map(move |p| (c, p)))
        .collect();
    let queue = Mutex::new(jobs);
    std::thread::scope(|scope| {
        for _ in 0..6 {
            scope.spawn(|| {
                loop {
                    let Some((case, page_seed)) = queue.lock().unwrap().pop() else {
                        return;
                    };
                    let (name, shots) = &cases[case];
                    let page = page_for(page_seed + 10);
                    let readings: Vec<(PageReading, Vec<String>)> = shots
                        .iter()
                        .enumerate()
                        .map(|(k, d)| {
                            read_shot(
                                &pool,
                                &page,
                                &Shot {
                                    degradation: d.clone(),
                                    seed: page_seed * 7919 + k as u64 * 104_729 + 17,
                                },
                            )
                        })
                        .collect();
                    let truth = readings[0].1.clone();
                    let single: Vec<(Errors, bool)> = readings
                        .iter()
                        .map(|(reading, _)| {
                            let body: Vec<String> = reading.body().map(OcrLine::text).collect();
                            (
                                page_errors(&truth, &body),
                                bocr_ocr::check_text(reading).is_clean(),
                            )
                        })
                        .collect();
                    let observations: Vec<_> = readings
                        .iter()
                        .enumerate()
                        .map(|(k, (reading, _))| observation(k as i64 + 1, reading))
                        .collect();
                    let book = bocr_ordering::solve(&observations, &[]);
                    let slot = book
                        .pages()
                        .max_by_key(|page| page.members.len())
                        .expect("a page")
                        .clone();
                    if book.pages().count() > 1 {
                        println!("{name}: shots split into {} pages", book.pages().count());
                    }
                    let fused: Vec<String> = slot.lines.iter().map(|l| l.text.clone()).collect();
                    if std::env::var("BOCR_EVAL_DUMP").is_ok() {
                        println!("== fused {name} page {page_seed}");
                        for line in &slot.lines {
                            println!(
                                "  {} {:.2} {}",
                                if line.suspect { "SUS" } else { "   " },
                                line.plausibility,
                                line.text
                            );
                        }
                    }
                    if std::env::var("BOCR_EVAL_DUMP").is_ok() {
                        let shots: Vec<String> = single
                            .iter()
                            .map(|(e, c): &(Errors, bool)| {
                                format!("{:.1}%{}", 100.0 * e.wer(), if *c { " clean" } else { "" })
                            })
                            .collect();
                        println!("== shots {name} page {page_seed}: {}", shots.join(", "));
                    }
                    rows.lock().unwrap().push(Row {
                        case: name,
                        single,
                        fused: page_errors(&truth, &fused),
                        fused_suspect: slot.suspect_lines,
                        fused_lines: slot.lines.len(),
                        fused_clean: bocr_ordering::page_text_clean(&slot),
                    });
                }
            });
        }
    });
    let rows = rows.into_inner().unwrap();
    println!(
        "\n{:<18}| {:>10} | {:>10} | {:>10} | {:>12} | {:>14}",
        "case", "mean shot", "best shot", "fused", "suspect/lns", "clean shots/fused"
    );
    // Verdict accuracy: "clean" should mean WER <= 1%.
    let (mut clean_ok, mut clean_bad, mut dirty_ok, mut dirty_bad) = (0, 0, 0, 0);
    let mut tally = |errors: &Errors, clean: bool| match (clean, errors.wer() <= 0.01) {
        (true, true) => clean_ok += 1,
        (true, false) => clean_bad += 1,
        (false, true) => dirty_ok += 1,
        (false, false) => dirty_bad += 1,
    };
    for (name, _) in &cases {
        let mine: Vec<&Row> = rows.iter().filter(|r| r.case == *name).collect();
        let mut single = Errors::default();
        let mut best = Errors::default();
        let mut fused = Errors::default();
        let (mut suspect, mut lines, mut clean_shots, mut shots, mut fused_clean) = (0, 0, 0, 0, 0);
        for row in &mine {
            for (errors, clean) in &row.single {
                single.add(*errors);
                tally(errors, *clean);
                clean_shots += usize::from(*clean);
                shots += 1;
            }
            best.add(
                row.single
                    .iter()
                    .map(|(e, _)| *e)
                    .min_by(|a, b| a.wer().total_cmp(&b.wer()))
                    .unwrap(),
            );
            fused.add(row.fused);
            tally(&row.fused, row.fused_clean);
            suspect += row.fused_suspect;
            lines += row.fused_lines;
            fused_clean += usize::from(row.fused_clean);
        }
        println!(
            "{:<18}| {:>9.1}% | {:>9.1}% | {:>9.1}% | {:>5}/{:<6} | {:>3}/{:<3} {:>3}/{:<3}",
            name,
            100.0 * single.wer(),
            100.0 * best.wer(),
            100.0 * fused.wer(),
            suspect,
            lines,
            clean_shots,
            shots,
            fused_clean,
            mine.len()
        );
    }
    println!(
        "\n\"clean\" verdicts (single shots and fused pages) vs WER <= 1%: \
         clean&good {clean_ok}, clean&bad {clean_bad}, flagged&good {dirty_ok}, flagged&bad {dirty_bad}"
    );
}
