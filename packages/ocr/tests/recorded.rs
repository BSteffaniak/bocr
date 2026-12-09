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

/// Shots with a typed truth page: (session, still, page).
const TRUTH_SHOTS: &[(&str, u32, u32)] = &[
    ("session-1", 1, 5),
    ("session-1", 2, 5),
    ("session-1", 3, 5),
    ("session-1", 4, 5),
    ("session-1", 5, 5),
    ("session-1", 6, 5),
    ("session-1", 7, 5),
    ("session-1", 8, 5),
    ("session-1", 10, 6),
    ("session-1", 11, 6),
    ("session-1", 12, 6),
    ("session-1", 13, 6),
    ("session-1", 14, 7),
    ("session-1", 15, 7),
    ("session-3", 2, 5),
    ("session-3", 3, 5),
    ("session-3", 4, 5),
    ("session-3", 5, 5),
    ("session-3", 6, 5),
    ("session-3", 7, 6),
    ("session-3", 9, 6),
    ("session-3", 10, 6),
    ("session-3", 11, 7),
    ("session-3", 12, 7),
];

/// A speed/accuracy variant of the full read: model and read options.
fn timing_variant(name: &str) -> Option<(&'static str, ReadOptions)> {
    let base = ReadOptions::default();
    let no_invert = || vec![("tessedit_do_invert".to_string(), "0".to_string())];
    Some(match name {
        // What the app ships and reads with.
        "base" => ("eng_fast", base),
        "xh20" => (
            "eng",
            ReadOptions {
                target_x_height: Some(20.0),
                ..base
            },
        ),
        "xh18" => (
            "eng",
            ReadOptions {
                target_x_height: Some(18.0),
                ..base
            },
        ),
        "xh16" => (
            "eng",
            ReadOptions {
                target_x_height: Some(16.0),
                ..base
            },
        ),
        "noinvert" => (
            "eng",
            ReadOptions {
                variables: no_invert(),
                ..base
            },
        ),
        "block" => (
            "eng",
            ReadOptions {
                layout: PageLayout::SingleBlock,
                ..base
            },
        ),
        "nocol" => (
            "eng",
            ReadOptions {
                split_columns: false,
                ..base
            },
        ),
        "colcut" => (
            "eng",
            ReadOptions {
                reread_columns: false,
                ..base
            },
        ),
        "fast-colcut" => (
            "eng_fast",
            ReadOptions {
                reread_columns: false,
                ..base
            },
        ),
        "fast-xh20-colcut" => (
            "eng_fast",
            ReadOptions {
                reread_columns: false,
                target_x_height: Some(20.0),
                ..base
            },
        ),
        "fast" => ("eng_fast", base),
        "fast-noinvert" => (
            "eng_fast",
            ReadOptions {
                variables: no_invert(),
                ..base
            },
        ),
        _ => return None,
    })
}

/// Speed profile of full reads on real pages (single-threaded, release), per variant:
/// time split (prepare, first pass, column re-reads, interpretation), quick margin pass and
/// WER per truth page. Uses the Android traineddata (`apps/android/generated/assets/
/// tessdata`) when present. `BOCR_TIMING_VARIANTS=base,xh20,...` (default `base`).
#[test]
#[ignore = "needs local recorded fixtures"]
fn recorded_timing() {
    let Some(dir) = fixtures() else {
        return;
    };
    let tessdata =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../apps/android/generated/assets/tessdata");
    let tessdata = tessdata.is_dir().then_some(tessdata);
    let variants = std::env::var("BOCR_TIMING_VARIANTS").unwrap_or_else(|_| "base".into());
    let images: Vec<(&str, u32, u32, bocr_vision_models::GrayImage)> = TRUTH_SHOTS
        .iter()
        .filter_map(|&(session, still, page)| {
            let bytes =
                std::fs::read(dir.join(format!("{session}/page-{still}-single.jpg"))).ok()?;
            Some((
                session,
                still,
                page,
                bocr_vision::decode_image(&bytes).expect("decode"),
            ))
        })
        .collect();
    println!(
        "\n{:<14} {:>6} {:>6} {:>6} {:>6} {:>6} {:>5} {:>6} | WER% s1: p5 p6 p7 | s3: p5 p6 p7 | all",
        "variant", "total", "prep", "first", "cols", "interp", "colrd", "quick"
    );
    for name in variants.split(',') {
        let Some((language, options)) = timing_variant(name) else {
            println!("unknown variant {name}");
            continue;
        };
        if let Some(dir) = &tessdata
            && !dir.join(format!("{language}.traineddata")).exists()
        {
            println!(
                "{name}: no {language}.traineddata in {}, skipped",
                dir.display()
            );
            continue;
        }
        let pool = OcrPool::new(OcrConfig {
            tessdata_dir: tessdata.clone(),
            fast_language: if tessdata.is_some() {
                "eng_fast"
            } else {
                "eng"
            }
            .to_string(),
            best_language: if tessdata.is_some() { language } else { "eng" }.to_string(),
            workers: 1,
        })
        .expect("pool");
        pool.warm_up().expect("warm up");
        let mut sums = [0.0_f64; 7];
        let mut wer: std::collections::BTreeMap<(&str, u32), (f32, u32)> =
            std::collections::BTreeMap::new();
        for (session, still, page, image) in &images {
            let quick = std::time::Instant::now();
            pool.quick_read(image, 300).expect("quick");
            sums[6] += quick.elapsed().as_secs_f64();
            let (reading, timings) = pool
                .full_read_timed(image, 300, &metrics(), &options)
                .expect("read");
            sums[0] += timings.total().as_secs_f64();
            sums[1] += timings.prepare.as_secs_f64();
            sums[2] += timings.first_pass.as_secs_f64();
            sums[3] += timings.columns.as_secs_f64();
            sums[4] += timings.interpret.as_secs_f64();
            sums[5] += f64::from(timings.column_reads);
            if std::env::var("BOCR_TIMING_DUMP").is_ok() {
                println!(
                    "  {session} still {still:2}: {:5.0} ms (first {:5.0}, cols {:5.0} x{})",
                    timings.total().as_secs_f64() * 1000.0,
                    timings.first_pass.as_secs_f64() * 1000.0,
                    timings.columns.as_secs_f64() * 1000.0,
                    timings.column_reads
                );
            }
            if let Some(truth) = truth(&dir, *page) {
                let body: Vec<String> = reading.body().map(OcrLine::text).collect();
                let entry = wer.entry((session, *page)).or_default();
                entry.0 += word_error_rate(&truth, &body);
                entry.1 += 1;
            }
        }
        let n = images.len().max(1) as f64;
        let ms = |i: usize| sums[i] / n * 1000.0;
        let mean = |session: &str, page: u32| {
            wer.get(&(session, page)).map_or_else(
                || "  -".to_string(),
                |(sum, count)| format!("{:4.1}", 100.0 * sum / *count as f32),
            )
        };
        let (all_sum, all_count) = wer
            .values()
            .fold((0.0, 0), |(s, c), (sum, count)| (s + sum, c + count));
        println!(
            "{name:<14} {:6.0} {:6.0} {:6.0} {:6.0} {:6.0} {:5.2} {:6.0} | {} {} {} | {} {} {} | {:4.2}",
            ms(0),
            ms(1),
            ms(2),
            ms(3),
            ms(4),
            sums[5] / n,
            ms(6),
            mean("session-1", 5),
            mean("session-1", 6),
            mean("session-1", 7),
            mean("session-3", 5),
            mean("session-3", 6),
            mean("session-3", 7),
            100.0 * all_sum / all_count.max(1) as f32,
        );
    }
}

/// Truth page of a recorded shot (`None`: no typed truth).
fn truth_page(session: &str, still: u32) -> Option<u32> {
    TRUTH_SHOTS
        .iter()
        .find(|(s, n, _)| *s == session && *n == still)
        .map(|(_, _, page)| *page)
}

/// Re-reads every page image of a `bocr replay` diagnostics directory (`BOCR_REPLAY_DIR`;
/// `BOCR_REPLAY_SESSION=session-1|session-3` picks the truth pages) with the phone's model
/// (`eng_fast` from the Android tessdata), with and without straightening fragmented
/// readings, and prints lines, suspect lines, WER and time per shot.
#[test]
#[ignore = "needs a local replay directory"]
fn replay_reread() {
    let (Ok(dir), Some(fixtures)) = (std::env::var("BOCR_REPLAY_DIR"), fixtures()) else {
        eprintln!("skipping: set BOCR_REPLAY_DIR");
        return;
    };
    let session = std::env::var("BOCR_REPLAY_SESSION").unwrap_or_else(|_| "session-1".into());
    let tessdata =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../apps/android/generated/assets/tessdata");
    let pool = OcrPool::new(OcrConfig {
        tessdata_dir: Some(tessdata),
        fast_language: "eng_fast".to_string(),
        best_language: "eng_fast".to_string(),
        workers: 1,
    })
    .expect("pool");
    let mut entries: Vec<(u32, String)> = std::fs::read_dir(&dir)
        .expect("replay dir")
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            let stem = name
                .strip_prefix("reading-")?
                .strip_suffix(".json")?
                .to_string();
            let still: u32 = stem.split('-').next()?.parse().ok()?;
            Some((still, stem))
        })
        .collect();
    entries.sort();
    println!(
        "\n{:>9} {:>4} | {:>18} | {:>18} | straightened",
        "shot", "page", "off: lns sus WER ms", "on: lns sus WER ms"
    );
    let mut totals = [0.0_f64; 2];
    for (still, stem) in entries {
        let Ok(bytes) = std::fs::read(Path::new(&dir).join(format!("page-{stem}.jpg"))) else {
            continue;
        };
        let image = bocr_vision::decode_image(&bytes).expect("decode");
        let text = std::fs::read_to_string(Path::new(&dir).join(format!("reading-{stem}.json")))
            .expect("reading");
        let value: serde_json::Value = serde_json::from_str(&text).expect("json");
        let stored: PageReading =
            serde_json::from_value(value["reading"].clone()).expect("reading");
        let occluded = stored
            .occluded
            .iter()
            .map(|b| bocr_vision_models::PixelRect {
                left: u32::try_from(b.left.max(0)).unwrap_or(0),
                top: u32::try_from(b.top.max(0)).unwrap_or(0),
                right: u32::try_from(b.right.max(0)).unwrap_or(0),
                bottom: u32::try_from(b.bottom.max(0)).unwrap_or(0),
            })
            .collect::<Vec<_>>();
        let page = truth_page(&session, still);
        let truth = page.and_then(|page| truth(&fixtures, page));
        let mut cells = Vec::new();
        let mut straightened = false;
        let mut stages = String::new();
        for (index, straighten) in [false, true].into_iter().enumerate() {
            let options = ReadOptions {
                occluded: occluded.clone(),
                straighten,
                ..ReadOptions::default()
            };
            let (reading, timings) = pool
                .full_read_timed(&image, 300, &metrics(), &options)
                .expect("read");
            totals[index] += timings.total().as_secs_f64();
            if straighten {
                let traced = std::time::Instant::now();
                let trace = bocr_ocr::trace_rows(&image);
                let trace_ms = traced.elapsed().as_secs_f64() * 1000.0;
                let (drift, bend, pitch) = trace.as_ref().map_or((0.0, 0.0, 0.0), |fit| {
                    (
                        fit.drift(image.width as f32, image.height as f32),
                        fit.bend(image.width as f32, image.height as f32),
                        fit.traced.as_ref().map_or(0.0, |t| t.pitch),
                    )
                });
                stages = format!(
                    "trace {trace_ms:3.0} ms drift {:4.2} bend {:4.2} pitches | ",
                    drift / pitch.max(1.0),
                    bend / pitch.max(1.0)
                );
                stages += &format!(
                    "first {:4.0} straighten {:4.0} (retries {}) columns {:4.0} (x{}) interpret {:3.0}",
                    timings.first_pass.as_secs_f64() * 1000.0,
                    timings.straighten.as_secs_f64() * 1000.0,
                    timings.retries,
                    timings.columns.as_secs_f64() * 1000.0,
                    timings.column_reads,
                    timings.interpret.as_secs_f64() * 1000.0
                );
            }
            straightened |= timings.straightened;
            let body: Vec<String> = reading.body().map(OcrLine::text).collect();
            let check = check_text(&reading);
            if std::env::var("BOCR_REPLAY_DUMP").is_ok_and(|dump| dump == stem) {
                println!("-- {stem} straighten={straighten}");
                for line in &reading.ocr.lines {
                    let b = line.bbox;
                    println!(
                        "   ({},{},{},{}) {}",
                        b.left,
                        b.top,
                        b.right,
                        b.bottom,
                        line.text()
                    );
                }
            }
            let cuts = (
                reading.body().filter(|line| line.cut_start).count(),
                reading.body().filter(|line| line.cut_end).count(),
            );
            cells.push(format!(
                "{:3} {:3} {:>5} {:5.0} cut {:2}<{:2}>",
                check.lines,
                check.suspect_lines,
                truth.as_ref().map_or_else(
                    || "-".to_string(),
                    |truth| format!("{:.1}", 100.0 * word_error_rate(truth, &body))
                ),
                timings.total().as_secs_f64() * 1000.0,
                cuts.0,
                cuts.1
            ));
        }
        println!(
            "{stem:>9} {:>4} | {} | {} | {} {}",
            page.map_or_else(|| "-".to_string(), |p| p.to_string()),
            cells[0],
            cells[1],
            if straightened { "yes" } else { "   " },
            stages
        );
    }
    println!(
        "total read time: off {:.1} s, on {:.1} s",
        totals[0], totals[1]
    );
}

/// Slanted cut-outs (`fixtures/recorded/marriage-family-life/slanted`): file stem, session,
/// still, the WER bound (percent) the full read must stay within (`None`: no truth) and the
/// largest fraction of suspect lines (shots with a hand on the page have more).
const SLANTED: &[(&str, &str, u32, Option<f32>, f32)] = &[
    ("session-1-redetect-2", "session-1", 2, Some(2.0), 0.3),
    ("session-1-redetect-11", "session-1", 11, Some(25.0), 0.45),
    ("session-3-redetect-7", "session-3", 7, Some(40.0), 0.75),
    ("session-3-redetect-8", "session-3", 8, None, 0.65),
];

fn slanted_reading(dir: &Path, stem: &str) -> Option<PageReading> {
    let text = std::fs::read_to_string(dir.join(format!("slanted/{stem}.json"))).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).expect("json");
    Some(serde_json::from_value(value["reading"].clone()).expect("reading"))
}

/// The fragmented readings of slanted shots are recognized as fragmented, clean readings
/// of the same pages are not (pure: no Tesseract).
#[test]
#[ignore = "needs local recorded fixtures"]
fn slanted_readings_are_detected() {
    let Some(dir) = fixtures() else {
        return;
    };
    for (stem, ..) in SLANTED {
        let Some(reading) = slanted_reading(&dir, stem) else {
            continue;
        };
        assert!(
            bocr_ocr::is_fragmented(&reading.ocr.lines, reading.ocr.width),
            "{stem} should read as fragmented"
        );
    }
    // (Stored still 14 is the old woven reading of a page with a neighbour strip: it is
    // fragmented too.)
    for still in [1, 3, 4, 7, 8, 15] {
        let Some(reading) = stored(&dir, still) else {
            continue;
        };
        assert!(
            !bocr_ocr::is_fragmented(&reading.ocr.lines, reading.ocr.width),
            "session-1 still {still} is a clean reading"
        );
    }
}

/// Slanted shots read whole once their rows are straightened (phone model `eng_fast`).
#[test]
#[ignore = "needs local recorded fixtures"]
fn slanted_shots_read_whole() {
    let Some(dir) = fixtures() else {
        return;
    };
    let tessdata =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../apps/android/generated/assets/tessdata");
    if !tessdata.is_dir() {
        eprintln!("skipping: no Android tessdata");
        return;
    }
    let pool = OcrPool::new(OcrConfig {
        tessdata_dir: Some(tessdata),
        fast_language: "eng_fast".to_string(),
        best_language: "eng_fast".to_string(),
        workers: 1,
    })
    .expect("pool");
    for &(stem, session, still, bound, suspect) in SLANTED {
        let (Ok(bytes), Some(stored)) = (
            std::fs::read(dir.join(format!("slanted/{stem}.jpg"))),
            slanted_reading(&dir, stem),
        ) else {
            continue;
        };
        let image = bocr_vision::decode_image(&bytes).expect("decode");
        let occluded = stored
            .occluded
            .iter()
            .map(|b| bocr_vision_models::PixelRect {
                left: u32::try_from(b.left.max(0)).unwrap_or(0),
                top: u32::try_from(b.top.max(0)).unwrap_or(0),
                right: u32::try_from(b.right.max(0)).unwrap_or(0),
                bottom: u32::try_from(b.bottom.max(0)).unwrap_or(0),
            })
            .collect();
        let options = ReadOptions {
            occluded,
            ..ReadOptions::default()
        };
        let (reading, timings) = pool
            .full_read_timed(&image, 300, &metrics(), &options)
            .expect("read");
        let check = check_text(&reading);
        let wer = truth_page(session, still)
            .and_then(|page| truth(&dir, page))
            .map(|truth| {
                let body: Vec<String> = reading.body().map(OcrLine::text).collect();
                100.0 * word_error_rate(&truth, &body)
            });
        println!(
            "{stem}: {} lines, {} suspect, WER {wer:?}, straightened {}, {} ms",
            check.lines,
            check.suspect_lines,
            timings.straightened,
            timings.total().as_millis()
        );
        assert!(timings.straightened, "{stem}: rows were not straightened");
        #[allow(clippy::cast_precision_loss)] // line counts
        let fraction = check.suspect_lines as f32 / check.lines.max(1) as f32;
        assert!(
            fraction <= suspect,
            "{stem}: {} of {} lines suspect",
            check.suspect_lines,
            check.lines
        );
        if let (Some(wer), Some(bound)) = (wer, bound) {
            assert!(wer <= bound, "{stem}: WER {wer:.1}% above {bound}%");
        }
    }
}
