//! End-to-end: synthetic book pages are "photographed" out of order (spreads
//! and single pages, a repeated spread, one page never captured), run through
//! the real pipeline (vision, Tesseract, storage, ordering, text), and the
//! result is checked.
//!
//! Slow (real OCR of ~10 pages): run with
//! `cargo test -p bocr_mobile_core --release --test end_to_end -- --ignored --nocapture`.

use std::time::Duration;

use bocr_mobile_core::{App, AppConfig, ExportFormat, ScanEvent};
use bocr_ocr::testing::SyntheticPage;
use bocr_ocr_models::PageLabel;
use bocr_ordering_models::Slot;
use bocr_vision_models::GrayImage;

const PPI: u32 = 200;

/// Deterministic English prose: every word is a dictionary word.
fn prose(seed: u64, sentences: usize) -> String {
    const SUBJECTS: &[&str] = &[
        "The keeper",
        "His daughter",
        "The old sailor",
        "A gull",
        "The lamp",
        "Her brother",
        "The village doctor",
        "The fisherman",
        "A stranger",
        "The tide",
    ];
    const VERBS: &[&str] = &[
        "watched",
        "followed",
        "remembered",
        "carried",
        "ignored",
        "painted",
        "counted",
        "answered",
        "repaired",
        "admired",
    ];
    const OBJECTS: &[&str] = &[
        "the narrow stairs",
        "a heavy rope",
        "the grey harbour",
        "the broken window",
        "an empty basket",
        "the evening storm",
        "the distant ships",
        "a faded letter",
        "the cold stones",
        "the bright lantern",
    ];
    const ENDINGS: &[&str] = &[
        "before the morning came",
        "while the wind grew stronger",
        "without saying a word",
        "as the light turned slowly",
        "until the bells were silent",
        "with patient care",
        "after the long winter",
        "near the edge of the cliff",
    ];
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(state >> 33).unwrap_or(0) % n
    };
    (0..sentences)
        .map(|_| {
            format!(
                "{} {} {} {}.",
                SUBJECTS[next(SUBJECTS.len())],
                VERBS[next(VERBS.len())],
                OBJECTS[next(OBJECTS.len())],
                ENDINGS[next(ENDINGS.len())]
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn render_page(number: u32) -> GrayImage {
    let paragraphs = [
        prose(u64::from(number) * 3, 6),
        prose(u64::from(number) * 3 + 1, 6),
        prose(u64::from(number) * 3 + 2, 5),
    ];
    let refs: Vec<&str> = paragraphs.iter().map(String::as_str).collect();
    let header = if number.is_multiple_of(2) {
        "THE LIGHTHOUSE"
    } else {
        "THE KEEPER"
    };
    SyntheticPage::novel(PPI)
        .with_header(header)
        .with_corner_number(&number.to_string())
        .with_body(&refs)
        .render()
}

/// Places pages on a dark "desk", side by side for a spread, with gutter shading.
fn photograph(pages: &[GrayImage]) -> GrayImage {
    let page_w = pages[0].width;
    let page_h = pages[0].height;
    let margin = page_h / 8;
    let width = page_w * u32::try_from(pages.len()).unwrap_or(1) + margin * 2;
    let height = page_h + margin * 2;
    let mut data = vec![55u8; (width * height) as usize];
    for (index, page) in pages.iter().enumerate() {
        let x0 = margin + page_w * u32::try_from(index).unwrap_or(0);
        for y in 0..page_h {
            for x in 0..page_w {
                let mut value = f32::from(page.get(x, y));
                if pages.len() == 2 {
                    // Darken toward the gutter.
                    let from_gutter = if index == 0 { page_w - x } else { x };
                    #[allow(clippy::cast_precision_loss)]
                    let shade = (from_gutter as f32 / (page_w as f32 * 0.08)).min(1.0);
                    value *= 0.75 + 0.25 * shade;
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    data[((margin + y) * width + x0 + x) as usize] = value as u8;
                }
            }
        }
    }
    GrayImage::new(width, height, data)
}

fn encode(image: &GrayImage) -> Vec<u8> {
    bocr_vision::encode_jpeg(image, 92).expect("encode photo")
}

#[test]
#[ignore = "slow: real OCR of a synthetic book"]
fn out_of_order_scan_produces_ordered_book_with_gap() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = App::open(AppConfig {
        storage_dir: dir.path().to_path_buf(),
        tessdata_dir: None,
        fast_language: "eng".to_string(),
        best_language: "eng".to_string(),
        ocr_workers: None,
    })
    .expect("open app");
    let book = app
        .create_book("The Lighthouse", Some("Test Author"))
        .expect("book");
    let pages: Vec<GrayImage> = (1..=8).map(render_page).collect();
    let page = |n: u32| pages[(n - 1) as usize].clone();

    // Out of order, a repeated spread, page 5 never captured.
    let photos = [
        photograph(&[page(2), page(3)]),
        photograph(&[page(6), page(7)]),
        photograph(&[page(1)]),
        photograph(&[page(2), page(3)]),
        photograph(&[page(8)]),
        photograph(&[page(4)]),
    ];
    let session = app.start_scan(book.id).expect("scan");
    let mut events = Vec::new();
    for (index, photo) in photos.iter().enumerate() {
        let trigger = u64::try_from(index).unwrap_or(0) + 1;
        let jpeg = encode(photo);
        let mut attempts = 0;
        while session.submit_still_jpeg(trigger, &jpeg, 0).is_err() {
            attempts += 1;
            assert!(attempts < 600, "pipeline stayed busy");
            events.extend(session.poll_events(Duration::from_millis(200)));
        }
    }
    session.finish_and_wait();
    events.extend(session.poll_events(Duration::ZERO));
    for event in &events {
        if !matches!(
            event,
            ScanEvent::CoverageChanged(_) | ScanEvent::CaptureFailed { .. }
        ) {
            eprintln!("{event:?}");
        }
    }
    assert!(
        !events.iter().any(|event| matches!(
            event,
            ScanEvent::CaptureFailed { message, .. } if !message.contains("slow down")
        )),
        "a capture failed"
    );

    let derived = app.derived(book.id).expect("derived");
    let sequence: Vec<String> = derived
        .ordered
        .slots
        .iter()
        .map(|slot| match slot {
            Slot::Page(page) => format!(
                "{}x{}",
                page.label
                    .map_or_else(|| "?".to_string(), |label| label.to_string()),
                page.members.len()
            ),
            Slot::Missing { label, .. } => format!("{label}-missing"),
        })
        .collect();
    eprintln!("sequence: {sequence:?}");
    for issue in &derived.ordered.issues {
        eprintln!(
            "issue: {}",
            bocr_mobile_core::overview::issue_message(issue, &derived.ordered)
        );
    }
    assert_eq!(
        sequence,
        ["1x1", "2x2", "3x2", "4x1", "5-missing", "6x1", "7x1", "8x1"]
    );
    assert!(derived.ordered.issues.iter().any(|issue| matches!(
        issue,
        bocr_ordering_models::Issue::Missing { label, .. } if *label == PageLabel::arabic(5)
    )));

    let text = app.book_text(book.id).expect("text");
    let sentences: Vec<&str> = text.sentences().map(|s| s.text.as_str()).collect();
    assert!(sentences.len() > 100, "only {} sentences", sentences.len());
    // The first sentence of page 1 comes first.
    let first = prose(3, 1);
    assert_eq!(sentences[0], first.as_str());

    for (format, name) in [
        (ExportFormat::Epub, "book.epub"),
        (ExportFormat::Pdf, "book.pdf"),
        (ExportFormat::Markdown, "book.md"),
    ] {
        let out = dir.path().join(name);
        app.export(book.id, format, &out).expect("export");
        assert!(
            std::fs::metadata(&out).expect("exported").len() > 1000,
            "{name}"
        );
    }
}

/// Cuts a box (fractions of width/height) out of a photo, as when the camera
/// frames only part of a page.
fn crop(image: &GrayImage, x0: f32, y0: f32, x1: f32, y1: f32) -> GrayImage {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let at = |fraction: f32, size: u32| ((fraction * size as f32).round() as u32).min(size);
    let (left, top) = (at(x0, image.width), at(y0, image.height));
    let (right, bottom) = (at(x1, image.width), at(y1, image.height));
    let mut data = Vec::with_capacity(((right - left) * (bottom - top)) as usize);
    for y in top..bottom {
        for x in left..right {
            data.push(image.get(x, y));
        }
    }
    GrayImage::new(right - left, bottom - top, data)
}

fn open_app(dir: &std::path::Path) -> App {
    App::open(AppConfig {
        storage_dir: dir.to_path_buf(),
        tessdata_dir: None,
        fast_language: "eng".to_string(),
        best_language: "eng".to_string(),
        ocr_workers: None,
    })
    .expect("open app")
}

fn scan(app: &App, book_id: i64, photos: &[GrayImage]) -> Vec<ScanEvent> {
    let session = app.start_scan(book_id).expect("scan");
    let mut events = Vec::new();
    for (index, photo) in photos.iter().enumerate() {
        let trigger = u64::try_from(index).unwrap_or(0) + 1;
        let jpeg = encode(photo);
        let mut attempts = 0;
        // A busy pipeline refuses the still (and queues a "slow down" event,
        // so polling returns at once): wait and resubmit.
        while session.submit_still_jpeg(trigger, &jpeg, 0).is_err() {
            attempts += 1;
            assert!(attempts < 600, "pipeline stayed busy");
            std::thread::sleep(Duration::from_millis(200));
            events.extend(session.poll_events(Duration::ZERO));
        }
    }
    session.finish_and_wait();
    events.extend(session.poll_events(Duration::ZERO));
    events
}

#[test]
#[ignore = "slow: real OCR of a synthetic book"]
fn partial_shots_are_stitched_into_whole_pages() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = open_app(dir.path());
    let book = app.create_book("Partial", None).expect("book");
    let diagnostics = dir.path().join("diagnostics");
    app.set_diagnostics_dir(Some(diagnostics.clone()));
    let pages: Vec<GrayImage> = (1..=4).map(render_page).collect();
    let photo = |n: u32| photograph(&[pages[(n - 1) as usize].clone()]);

    // Every page only in parts: top and bottom with a few lines of overlap,
    // or left and right with the lines cut mid-word. Shuffled.
    let photos = [
        crop(&photo(2), 0.0, 0.42, 1.0, 1.0),
        crop(&photo(1), 0.0, 0.0, 1.0, 0.62),
        crop(&photo(3), 0.0, 0.0, 0.68, 1.0),
        crop(&photo(4), 0.0, 0.45, 1.0, 1.0),
        crop(&photo(1), 0.0, 0.40, 1.0, 1.0),
        crop(&photo(3), 0.32, 0.0, 1.0, 1.0),
        crop(&photo(2), 0.0, 0.0, 1.0, 0.60),
        crop(&photo(4), 0.0, 0.0, 1.0, 0.63),
    ];
    let events = scan(&app, book.id, &photos);
    for event in &events {
        if let ScanEvent::PageAccepted { .. } = event {
            eprintln!("{event:?}");
        }
    }

    let derived = app.derived(book.id).expect("derived");
    let sequence: Vec<String> = derived
        .ordered
        .slots
        .iter()
        .map(|slot| match slot {
            Slot::Page(page) => format!(
                "{}x{}",
                page.label
                    .map_or_else(|| "?".to_string(), |label| label.to_string()),
                page.members.len()
            ),
            Slot::Missing { label, .. } => format!("{label}-missing"),
        })
        .collect();
    eprintln!("sequence: {sequence:?}");

    // The session's diagnostics are complete once its OCR is done.
    let session_dir = std::fs::read_dir(&diagnostics)
        .expect("diagnostics dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.is_dir())
        .expect("session dir");
    for name in [
        "complete.json",
        "pages.json",
        "book.txt",
        "events.jsonl",
        "frames.jsonl",
    ] {
        assert!(session_dir.join(name).exists(), "missing {name}");
    }
    let files: Vec<String> = std::fs::read_dir(&session_dir)
        .expect("session files")
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    for prefix in ["still-", "page-", "ocr-", "reading-"] {
        assert_eq!(
            files.iter().filter(|name| name.starts_with(prefix)).count(),
            photos.len(),
            "{prefix} files: {files:?}"
        );
    }
    let pages: serde_json::Value =
        serde_json::from_slice(&std::fs::read(session_dir.join("pages.json")).expect("pages.json"))
            .expect("pages json");
    assert_eq!(pages.as_array().map(Vec::len), Some(4), "{pages:#}");
    let events = std::fs::read_to_string(session_dir.join("events.jsonl")).expect("events");
    assert_eq!(events.matches("PageAccepted").count(), photos.len());

    let text = app.book_text(book.id).expect("text");
    let book_sentences: Vec<String> = text.sentences().map(|s| s.text.clone()).collect();
    let mut expected = 0;
    let mut found = 0;
    let mut last_position = 0;
    let mut in_order = true;
    for number in 1..=4_u64 {
        for paragraph in 0..3 {
            let count = if paragraph == 2 { 5 } else { 6 };
            let truth = prose(number * 3 + paragraph, count);
            for sentence in truth.split_inclusive('.').map(str::trim) {
                expected += 1;
                if let Some(position) = book_sentences.iter().position(|s| s == sentence) {
                    found += 1;
                    in_order &= position >= last_position;
                    last_position = position;
                } else {
                    eprintln!("missing p.{number}: {sentence}");
                }
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let recall = f64::from(found) / f64::from(expected);
    eprintln!("sentence recall {found}/{expected} = {recall:.3}, in order: {in_order}");
    assert_eq!(sequence, ["1x2", "2x2", "3x2", "4x2"]);
    assert!(recall >= 0.9, "recall {recall:.3}");
    assert!(in_order);
}

#[test]
#[ignore = "slow: real OCR of a synthetic book"]
fn shots_read_by_an_older_pipeline_are_reread_after_a_session() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = open_app(dir.path());
    let book = app.create_book("Reread", None).expect("book");
    scan(&app, book.id, &[photograph(&[render_page(3)])]);
    let derived = app.derived(book.id).expect("derived");
    let (id, stored) = derived
        .observations
        .iter()
        .next()
        .map(|(id, stored)| (*id, stored.clone()))
        .expect("observation");
    let good = stored.reading.clone().expect("reading");
    assert_eq!(good.pipeline_version, bocr_mobile_core::PIPELINE_VERSION);

    // Pretend an older pipeline read it badly.
    let mut old = good.clone();
    old.pipeline_version = 0;
    for line in &mut old.ocr.lines {
        for word in &mut line.words {
            word.text = "garbled".into();
        }
    }
    // Written through a second handle on the same storage.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let library = bocr_library::Library::open(dir.path())
            .await
            .expect("library");
        library
            .set_reading(id, &old)
            .await
            .expect("store old reading");
    });
    app.reload(book.id);
    assert!(
        app.book_text(book.id)
            .expect("text")
            .sentences()
            .any(|s| s.text.contains("garbled"))
    );

    // Any session finishing re-reads it from its stored image.
    scan(&app, book.id, &[]);
    let derived = app.derived(book.id).expect("derived");
    let reread = derived.observations[&id].reading.clone().expect("reading");
    assert_eq!(reread.pipeline_version, bocr_mobile_core::PIPELINE_VERSION);
    let text = app.book_text(book.id).expect("text");
    assert!(!text.sentences().any(|s| s.text.contains("garbled")));
    assert!(text.sentences().count() > 10);
}
