//! End-to-end OCR of synthetic pages rendered with DejaVu Serif (real Tesseract).

use std::sync::OnceLock;
use std::time::Instant;

use bocr_ocr::testing::{SAMPLE_PROSE, SyntheticPage};
use bocr_ocr::{OcrConfig, OcrPool};
use bocr_ocr_models::{HorizontalPosition, MarginPosition, PageLabel, QualityGrade};
use bocr_vision_models::FrameMetrics;

const PPI: u32 = 300;

fn pool() -> &'static OcrPool {
    static POOL: OnceLock<OcrPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool = OcrPool::new(OcrConfig {
            workers: 2,
            ..OcrConfig::default()
        })
        .expect("pool");
        pool.warm_up().expect("warm up");
        pool
    })
}

fn sharp() -> FrameMetrics {
    FrameMetrics {
        sharpness: 400.0,
        brightness: 180.0,
        ..FrameMetrics::default()
    }
}

#[test]
fn full_read_novel_page() {
    let page = SyntheticPage::novel(PPI)
        .with_header("THE LIGHTHOUSE")
        .with_corner_number("142")
        .with_body(SAMPLE_PROSE)
        .with_max_lines(25)
        .render();
    let started = Instant::now();
    let reading = pool().full_read(&page, PPI, &sharp()).expect("full read");
    eprintln!(
        "full_read {}x{} took {} ms",
        page.width,
        page.height,
        started.elapsed().as_millis()
    );
    eprintln!("{:#?}", reading.quality);

    let number = reading.printed_number.as_ref().expect("page number");
    assert_eq!(number.label, PageLabel::arabic(142));
    assert_eq!(number.position, MarginPosition::Header);
    // Even pages are verso: the number sits in the left (outer) corner.
    assert_eq!(number.horizontal, HorizontalPosition::Left);
    assert!(number.confidence > 0.7, "{number:?}");
    assert_eq!(reading.header_text.as_deref(), Some("THE LIGHTHOUSE"));
    assert_eq!(reading.footer_text, None);

    let body = reading.body_text();
    assert!(body.starts_with("The morning came slowly"), "{body}");
    assert!(!body.contains("142"), "{body}");
    assert!(!body.contains("LIGHTHOUSE"), "{body}");
    assert_eq!(reading.body_lines.len(), 25);
    assert!(
        reading.quality.dictionary_ratio > 0.95,
        "{:?}",
        reading.quality
    );
    assert!(reading.quality.word_count > 200, "{:?}", reading.quality);
    assert_eq!(reading.quality.grade, QualityGrade::Good);
    assert_eq!(reading.quality.issues, Vec::new(), "{:?}", reading.quality);
}

#[test]
fn quick_read_novel_page() {
    let page = SyntheticPage::novel(PPI)
        .with_header("THE LIGHTHOUSE")
        .with_corner_number("142")
        .with_body(SAMPLE_PROSE)
        .render();
    let pool = pool();
    // First call measures steady state: the fast engine was created by warm_up.
    let started = Instant::now();
    let quick = pool.quick_read(&page, PPI).expect("quick read");
    let elapsed = started.elapsed();
    eprintln!("quick_read took {} ms: {quick:?}", elapsed.as_millis());
    let number = quick.printed_number.expect("page number");
    assert_eq!(number.label, PageLabel::arabic(142));
    assert_eq!(number.horizontal, HorizontalPosition::Left);
    assert_eq!(quick.header_text.as_deref(), Some("THE LIGHTHOUSE"));
    assert!(quick.confidence > 70.0);
    assert!(
        elapsed.as_millis() < 2000,
        "quick read too slow: {elapsed:?}"
    );
}

#[test]
fn recto_page_number_on_the_right() {
    let page = SyntheticPage::novel(PPI)
        .with_header("VIRGINIA WOOLF")
        .with_corner_number("89")
        .with_body(&SAMPLE_PROSE[2..])
        .render();
    let quick = pool().quick_read(&page, PPI).expect("quick read");
    let number = quick.printed_number.expect("page number");
    assert_eq!(number.label, PageLabel::arabic(89));
    assert_eq!(number.horizontal, HorizontalPosition::Right);
    assert_eq!(quick.header_text.as_deref(), Some("VIRGINIA WOOLF"));
}

#[test]
fn roman_front_matter_page() {
    let page = SyntheticPage::novel(PPI)
        .with_footer_number("xiv")
        .with_body(&SAMPLE_PROSE[..3])
        .render();
    let reading = pool().full_read(&page, PPI, &sharp()).expect("full read");
    let number = reading.printed_number.as_ref().expect("page number");
    assert_eq!(number.label, PageLabel::roman(14));
    assert_eq!(number.position, MarginPosition::Footer);
    assert_eq!(number.horizontal, HorizontalPosition::Center);
    assert_eq!(reading.header_text, None);
    assert_eq!(reading.footer_text, None);
    assert!(!reading.body_text().contains("xiv"));

    let started = Instant::now();
    let quick = pool().quick_read(&page, PPI).expect("quick read");
    eprintln!(
        "quick_read (footer roman) took {} ms",
        started.elapsed().as_millis()
    );
    assert_eq!(
        quick.printed_number.map(|number| number.label),
        Some(PageLabel::roman(14))
    );
}

#[test]
fn chapter_opener_with_footer_number() {
    let page = SyntheticPage::novel(PPI)
        .with_chapter_heading("CHAPTER SEVEN")
        .with_footer_number("37")
        .with_body(&SAMPLE_PROSE[..3])
        .render();
    let reading = pool().full_read(&page, PPI, &sharp()).expect("full read");
    let number = reading.printed_number.as_ref().expect("page number");
    assert_eq!(number.label, PageLabel::arabic(37));
    assert_eq!(number.position, MarginPosition::Footer);
    assert_eq!(reading.header_text, None);
    assert!(reading.body_text().starts_with("CHAPTER SEVEN"));
    assert_eq!(reading.quality.grade, QualityGrade::Good);
}
