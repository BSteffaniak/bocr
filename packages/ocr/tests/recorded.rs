//! OCR on a real recorded scanning session (Pixel 7a photos of a printed book).
//!
//! The session lives in `fixtures/recorded/marriage-family-life/session-1` (gitignored,
//! copyrighted); the tests skip when it is absent. Ground truth for some pages is in
//! `fixtures/recorded/marriage-family-life/truth/page-<n>.txt` (optional).
//!
//! ```sh
//! cargo test -p bocr_ocr --release --test recorded -- --ignored --nocapture
//! ```
//!
//! * `recorded_margins_reinterpreted`: re-runs layout interpretation on the stored device
//!   readings (no Tesseract) and checks every page number read is the true one.
//! * `recorded_full_reads`: re-runs Tesseract on the rectified page cut-outs and prints
//!   label, running title and word error rate against the truth files.
//!
//! Environment: `BOCR_RECORDED_STILLS=1,2,14` selects stills for the full reads (default:
//! those with truth pages, 1-8 and 14-15); `BOCR_RECORDED_OUT=<dir>` writes each still's
//! body text and reading there; `BOCR_RECORDED_LAYOUT=auto|nocol` reads with automatic
//! layout or without the two-column safety net.

#![allow(clippy::cast_precision_loss)] // word counts are small

#[allow(dead_code)] // shared with the synthetic evaluation, which uses more of it
#[path = "eval_support/score.rs"]
mod score;

use std::path::{Path, PathBuf};

use bocr_ocr::{OcrConfig, OcrPool, PageLayout, ReadOptions, check_text, interpret};
use bocr_ocr_models::{OcrLine, PageLabel, PageReading};
use bocr_vision_models::FrameMetrics;

/// True printed page of each recorded still (`None`: not a text page).
const PAGES: &[(u32, Option<u32>)] = &[
    (1, Some(5)),
    (2, Some(5)),
    (3, Some(5)),
    (4, Some(5)),
    (5, Some(5)),
    (6, Some(5)),
    (7, Some(5)),
    (8, Some(5)),
    (9, None),
    (10, Some(6)),
    (11, Some(6)),
    (12, Some(6)),
    (13, Some(6)),
    (14, Some(7)),
    (15, Some(7)),
    (16, Some(8)),
    (18, Some(8)),
    (19, Some(9)),
    (20, Some(9)),
];

fn fixtures() -> Option<PathBuf> {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/recorded/marriage-family-life");
    if dir.join("session-1").is_dir() {
        Some(dir)
    } else {
        eprintln!("skipping: no recorded fixtures at {}", dir.display());
        None
    }
}

fn stored(dir: &Path, still: u32) -> Option<PageReading> {
    let path = dir.join(format!("session-1/reading-{still}-single.json"));
    let text = std::fs::read_to_string(path).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).expect("reading json");
    Some(serde_json::from_value(value["reading"].clone()).expect("reading"))
}

fn label(reading: &PageReading) -> String {
    reading
        .printed_number
        .as_ref()
        .map_or_else(|| "-".to_string(), |number| number.label.to_string())
}

fn metrics() -> FrameMetrics {
    FrameMetrics {
        sharpness: 300.0,
        ..FrameMetrics::default()
    }
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn recorded_margins_reinterpreted() {
    let Some(dir) = fixtures() else {
        return;
    };
    let mut wrong = Vec::new();
    for &(still, page) in PAGES {
        let Some(reading) = stored(&dir, still) else {
            continue;
        };
        let before = label(&reading);
        let again = interpret(reading.ocr.clone(), &metrics());
        println!(
            "still {still:2} page {:>2} | stored {before:>3} | now {:>3} conf {:.2} | header {:?} | footer {:?} | body {} lines",
            page.map_or_else(|| "-".to_string(), |p| p.to_string()),
            label(&again),
            again
                .printed_number
                .as_ref()
                .map_or(0.0, |number| number.confidence),
            again.header_text,
            again.footer_text,
            again.body_lines.len(),
        );
        if let Some(number) = &again.printed_number
            && page.is_none_or(|page| number.label != PageLabel::arabic(page))
        {
            wrong.push((still, number.label));
        }
    }
    assert!(wrong.is_empty(), "false page numbers: {wrong:?}");
}

/// Words for scoring as the truth README says: case-insensitive, curly quotes and
/// apostrophes as ASCII, dashes as `-`, punctuation stripped at word edges, lone digits
/// (footnote markers) dropped.
fn scoring_words(text: &str) -> Vec<String> {
    score::normalize(&text.to_lowercase())
        .split(' ')
        .map(|word| {
            word.trim_matches(|c: char| !c.is_alphanumeric())
                .to_string()
        })
        .filter(|word| {
            !word.is_empty() && !(word.len() == 1 && word.chars().all(|c| c.is_ascii_digit()))
        })
        .collect()
}

/// Word error rate of `body` lines against `truth` text.
fn word_error_rate(truth: &str, body: &[String]) -> f32 {
    let truth = scoring_words(truth);
    let ocr = scoring_words(&body.join(" "));
    score::edit_distance(&truth, &ocr) as f32 / truth.len().max(1) as f32
}

/// Read options: defaults, or `BOCR_RECORDED_LAYOUT=auto` / `nocol` for comparisons.
fn options() -> ReadOptions {
    match std::env::var("BOCR_RECORDED_LAYOUT").as_deref() {
        Ok("auto") => ReadOptions {
            layout: PageLayout::Auto,
            ..ReadOptions::default()
        },
        Ok("nocol") => ReadOptions {
            split_columns: false,
            ..ReadOptions::default()
        },
        _ => ReadOptions::default(),
    }
}

/// Truth body words of `page`, if typed.
fn truth(dir: &Path, page: u32) -> Option<String> {
    std::fs::read_to_string(dir.join(format!("truth/page-{page}.txt"))).ok()
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn recorded_full_reads() {
    let Some(dir) = fixtures() else {
        return;
    };
    let selected: Vec<u32> = std::env::var("BOCR_RECORDED_STILLS").map_or_else(
        |_| vec![1, 2, 3, 4, 5, 6, 7, 8, 14, 15],
        |list| {
            list.split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect()
        },
    );
    let out = std::env::var("BOCR_RECORDED_OUT").ok();
    let pool = OcrPool::new(OcrConfig {
        workers: 4,
        ..OcrConfig::default()
    })
    .expect("pool");
    let results = std::sync::Mutex::new(Vec::new());
    let queue = std::sync::Mutex::new(selected);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let Some(still) = queue.lock().unwrap().pop() else {
                        return;
                    };
                    let path = dir.join(format!("session-1/page-{still}-single.jpg"));
                    let Ok(bytes) = std::fs::read(&path) else {
                        continue;
                    };
                    let image = bocr_vision::decode_image(&bytes).expect("decode");
                    let reading = pool
                        .full_read_with(&image, 300, &metrics(), &options())
                        .expect("read");
                    results.lock().unwrap().push((still, reading));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(still, _)| *still);
    println!(
        "\n{:>5} {:>4} | {:>5} {:>7} {:>7} | {:>6} {:>5} | {:<10} | header / footer",
        "still", "page", "label", "WER%", "device", "lines", "susp", "grade"
    );
    for (still, reading) in &results {
        let page = PAGES
            .iter()
            .find(|(s, _)| s == still)
            .and_then(|(_, page)| *page);
        let body: Vec<String> = reading.body().map(OcrLine::text).collect();
        let truth = page.and_then(|page| truth(&dir, page));
        let wer = truth.as_ref().map(|truth| word_error_rate(truth, &body));
        let device = stored(&dir, *still).and_then(|stored| {
            let body: Vec<String> = stored.body().map(OcrLine::text).collect();
            truth.as_ref().map(|truth| word_error_rate(truth, &body))
        });
        let check = check_text(reading);
        println!(
            "{still:>5} {:>4} | {:>5} {:>7} {:>7} | {:>6} {:>5} | {:<10} | {:?} / {:?}",
            page.map_or_else(|| "-".to_string(), |p| p.to_string()),
            label(reading),
            wer.map_or_else(|| "-".to_string(), |w| format!("{:.1}", 100.0 * w)),
            device.map_or_else(|| "-".to_string(), |w| format!("{:.1}", 100.0 * w)),
            check.lines,
            check.suspect_lines,
            format!("{:?}", reading.quality.grade),
            reading.header_text,
            reading.footer_text,
        );
        if let Some(out) = &out {
            std::fs::create_dir_all(out).expect("out dir");
            std::fs::write(format!("{out}/still-{still}.txt"), body.join("\n")).expect("write");
            let json = serde_json::to_string(reading).expect("json");
            std::fs::write(format!("{out}/reading-{still}.json"), json).expect("write");
        }
    }
}

/// Lists the suspect body lines (as [`bocr_ocr::assess_line`] sees them now) of every
/// reading in a `bocr_cli replay` diagnostics directory (`BOCR_REPLAY_DIR`, e.g.
/// `target/replay/x/diagnostics/session-1`), to review false flags by eye.
#[test]
#[ignore = "needs a local replay directory"]
fn replay_suspect_lines() {
    let Ok(dir) = std::env::var("BOCR_REPLAY_DIR") else {
        eprintln!("skipping: set BOCR_REPLAY_DIR");
        return;
    };
    let (mut lines, mut suspect) = (0, 0);
    for &(still, _) in PAGES {
        let path = Path::new(&dir).join(format!("reading-{still}-single.json"));
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let value: serde_json::Value = serde_json::from_str(&text).expect("reading json");
        let reading: PageReading =
            serde_json::from_value(value["reading"].clone()).expect("reading");
        for line in reading.body() {
            lines += 1;
            if bocr_ocr::assess_line(line).suspect {
                suspect += 1;
                println!(
                    "still {still:2} {}{}{} | {}",
                    if line.layout_suspect { "L" } else { " " },
                    if line.cut_start { "<" } else { " " },
                    if line.cut_end { ">" } else { " " },
                    line.text()
                );
            }
        }
    }
    println!("{suspect} of {lines} body lines suspect");
}
