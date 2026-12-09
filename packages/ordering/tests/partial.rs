//! Partial captures: every page shot only as 2-3 partial images (vertical
//! crops, left/right crops, occluded corners) that together cover it.

use bocr_ocr_models::{BBox, OcrLine, OcrWord, PageLabel, QualityGrade};
use bocr_ordering::testing::{
    Book, BookSpec, Crop, Evaluation, Recall, ScanSpec, crop_page, evaluate, generate_book,
    line_recall, perturb, simulate_scan,
};
use bocr_ordering::{cluster, completeness, solve};
use bocr_ordering_models::{Observation, SpreadSide};

fn partial_spec(spreads: bool) -> ScanSpec {
    ScanSpec {
        spreads,
        partial: 1.0,
        ..ScanSpec::default()
    }
}

fn run(spec: &ScanSpec, book_seed: u64, scan_seed: u64, duplicate: f64) -> (Evaluation, Recall) {
    let book = generate_book(&BookSpec::default(), book_seed);
    let mut scan = simulate_scan(&book, spec, scan_seed);
    perturb(&mut scan, scan_seed ^ 0x5eed, 0.0, duplicate);
    let solved = solve(&scan.observations, &[]);
    // Deterministic and independent of input order.
    let mut reversed = scan.observations.clone();
    reversed.reverse();
    assert_eq!(solve(&reversed, &[]), solved);
    (
        evaluate(&book, &scan, &solved),
        line_recall(&book, &scan, &solved),
    )
}

/// Totals over a sweep of books.
#[derive(Debug, Default)]
struct Totals {
    books: usize,
    captured: usize,
    pages: usize,
    split: usize,
    impure: usize,
    lost: usize,
    order_errors: usize,
    gap_errors: usize,
    missing_errors: usize,
    recall: Recall,
    failures: Vec<(u64, Evaluation)>,
}

impl Totals {
    fn add(&mut self, seed: u64, eval: Evaluation, recall: Recall) {
        self.books += 1;
        self.captured += eval.captured;
        self.pages += eval.pages;
        self.split += eval.split.len();
        self.impure += eval.impure.len();
        self.lost += eval.lost.len();
        self.order_errors += eval.order_errors.len();
        self.gap_errors += eval.gap_errors.len();
        self.missing_errors += eval.unreported_missing.len() + eval.false_missing.len();
        self.recall.lines += recall.lines;
        self.recall.found += recall.found;
        self.recall.ordered += recall.ordered;
        self.recall.spurious += recall.spurious;
        if !eval.is_perfect() {
            self.failures.push((seed, eval));
        }
    }

    fn report(&self, name: &str) {
        println!(
            "{name}: {} books, {} captured pages -> {} slots; split {}, impure {}, lost {}, \
             order errors {}, gap errors {}, missing errors {}; lines {} found {:.4} ordered {:.4} \
             spurious {}",
            self.books,
            self.captured,
            self.pages,
            self.split,
            self.impure,
            self.lost,
            self.order_errors,
            self.gap_errors,
            self.missing_errors,
            self.recall.lines,
            self.recall.found_ratio(),
            self.recall.ordered_ratio(),
            self.recall.spurious,
        );
    }

    /// Identity and order hold up: never a false merge or a lost page, and
    /// split pages (a partial shot sharing too little text with the rest of
    /// its page) and the order and gap errors they cause stay rare.
    fn assert_sound(&self, max_split_share: f64) {
        assert_eq!(self.impure, 0, "{:#?}", self.failures);
        assert_eq!(self.lost, 0, "{:#?}", self.failures);
        let captured = f64::from(u32::try_from(self.captured).unwrap());
        let split = f64::from(u32::try_from(self.split).unwrap());
        assert!(split <= captured * max_split_share, "{:#?}", self.failures);
        assert!(
            self.order_errors + self.gap_errors + self.missing_errors <= 2 * self.split + 1,
            "{:#?}",
            self.failures
        );
    }
}

fn sweep(spec: &ScanSpec, seeds: u64, offset: u64) -> Totals {
    let mut totals = Totals::default();
    for seed in 0..seeds {
        let (eval, recall) = run(spec, seed, seed + offset, 0.15);
        totals.add(seed, eval, recall);
    }
    totals
}

/// Every page captured only as 2-3 partial shots (random crop kinds and shot
/// order, OCR noise, garbled cut-edge lines, misread and missing page
/// numbers, 15% duplicated shots, skips and backtracking), single pages.
#[test]
fn every_page_only_partially_captured_single_pages() {
    let totals = sweep(&partial_spec(false), 12, 300);
    totals.report("partial single");
    totals.assert_sound(0.03);
    assert!(totals.recall.found_ratio() >= 0.97, "{:?}", totals.recall);
    assert!(totals.recall.ordered_ratio() >= 0.97, "{:?}", totals.recall);
}

/// As above, spreads.
#[test]
fn every_page_only_partially_captured_spreads() {
    let totals = sweep(&partial_spec(true), 12, 400);
    totals.report("partial spreads");
    totals.assert_sound(0.03);
    assert!(totals.recall.found_ratio() >= 0.97, "{:?}", totals.recall);
    assert!(totals.recall.ordered_ratio() >= 0.97, "{:?}", totals.recall);
}

/// Half the pages captured whole, half as partial shots.
#[test]
fn mixed_partial_and_whole_shots() {
    let spec = ScanSpec {
        partial: 0.5,
        ..ScanSpec::default()
    };
    let totals = sweep(&spec, 12, 500);
    totals.report("partial mixed");
    totals.assert_sound(0.01);
    assert!(totals.recall.found_ratio() >= 0.97, "{:?}", totals.recall);
    assert!(totals.recall.ordered_ratio() >= 0.97, "{:?}", totals.recall);
}

fn book() -> Book {
    generate_book(
        &BookSpec {
            roman_pages: 0,
            arabic_pages: 40,
            chapters: 3,
            blank_before_chapter: 0.0,
        },
        21,
    )
}

/// Physical index of the full (not chapter-opener) page with the most lines.
fn full_page(book: &Book, from: usize) -> usize {
    (from..book.pages.len())
        .find(|p| book.pages[*p].printed && book.pages[*p].lines.len() >= 24)
        .unwrap()
}

/// Clean whole shots of every page except `skip`, ids from 1.
fn whole_shots(book: &Book, skip: &[usize]) -> Vec<Observation> {
    (0..book.pages.len())
        .filter(|p| !skip.contains(p) && !book.pages[*p].blank)
        .map(|p| {
            let id = i64::try_from(p).unwrap() + 1;
            crop_page(
                book,
                p,
                &Crop::whole(book.pages[p].lines.len()),
                id,
                u64::try_from(id).unwrap() * 10,
            )
        })
        .collect()
}

#[test]
fn left_and_right_crops_fuse_into_full_lines() {
    let book = book();
    let target = full_page(&book, 10);
    let lines = book.pages[target].lines.len();
    let mut observations = whole_shots(&book, &[target]);
    // Left 70% and right 70% of every line; only the right shot (recto) or
    // the left shot (verso) shows the page number.
    let left = Crop {
        right: 42,
        ..Crop::whole(lines)
    };
    let right = Crop {
        left: 18,
        ..Crop::whole(lines)
    };
    observations.push(crop_page(&book, target, &left, 1001, 105));
    observations.push(crop_page(&book, target, &right, 1002, 106));
    let solved = solve(&observations, &[]);
    let page = solved.page_of(1001).unwrap();
    assert_eq!(page.members, vec![1001, 1002]);
    assert_eq!(page.label, Some(book.pages[target].label));
    let text: Vec<&str> = page.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(text, book.pages[target].lines);
    let estimate = completeness(&solved)[&page.key];
    assert!(
        (estimate.fraction - 1.0).abs() < f32::EPSILON,
        "{estimate:?}"
    );
}

#[test]
fn top_and_bottom_crops_with_one_number_merge() {
    let book = book();
    let target = full_page(&book, 20);
    let lines = book.pages[target].lines.len();
    let mut observations = whole_shots(&book, &[target]);
    // Top 60% (no page number) and bottom 55%: they share ~4 lines.
    let top = Crop {
        bottom: lines * 6 / 10,
        ..Crop::whole(lines)
    };
    let bottom = Crop {
        top: lines * 45 / 100,
        ..Crop::whole(lines)
    };
    observations.push(crop_page(&book, target, &bottom, 2001, 205));
    observations.push(crop_page(&book, target, &top, 2002, 206));
    assert!(
        observations[observations.len() - 2]
            .printed_number
            .is_some()
    );
    assert!(
        observations[observations.len() - 1]
            .printed_number
            .is_none()
    );
    let solved = solve(&observations, &[]);
    let page = solved.page_of(2001).unwrap();
    assert_eq!(page.members, vec![2001, 2002]);
    let text: Vec<&str> = page.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(text, book.pages[target].lines);
    let labels: Vec<_> = solved.pages().filter_map(|p| p.label).collect();
    assert_eq!(
        labels.len(),
        book.pages.iter().filter(|p| !p.blank).count() - 1 + 1
    );
    assert!(labels.windows(2).all(|w| w[0] < w[1]), "{labels:?}");
}

#[test]
fn completeness_flags_partially_captured_pages() {
    let book = book();
    let top_only = full_page(&book, 10);
    let left_only = full_page(&book, top_only + 1);
    let mut observations = whole_shots(&book, &[top_only, left_only]);
    let lines = |p: usize| book.pages[p].lines.len();
    observations.push(crop_page(
        &book,
        top_only,
        &Crop {
            bottom: lines(top_only) * 6 / 10,
            ..Crop::whole(lines(top_only))
        },
        3001,
        305,
    ));
    observations.push(crop_page(
        &book,
        left_only,
        &Crop {
            right: 36,
            ..Crop::whole(lines(left_only))
        },
        3002,
        306,
    ));
    let solved = solve(&observations, &[]);
    let estimates = completeness(&solved);
    let top = estimates[&3001];
    assert!((0.5..0.7).contains(&top.fraction), "{top:?}");
    assert!((top.horizontal - 1.0).abs() < f32::EPSILON, "{top:?}");
    let left = estimates[&3002];
    assert!((0.5..0.75).contains(&left.horizontal), "{left:?}");
    assert!((left.vertical - 1.0).abs() < f32::EPSILON, "{left:?}");
    // Every other page (openers and chapter ends included) is complete.
    for page in solved.pages() {
        if page.key != 3001 && page.key != 3002 {
            let estimate = estimates[&page.key];
            assert!(
                (estimate.fraction - 1.0).abs() < f32::EPSILON,
                "{:?} {estimate:?}\n{}\n{:#?}",
                page.label,
                page.text(),
                solved
                    .slots
                    .iter()
                    .map(|s| match s {
                        bocr_ordering_models::Slot::Page(p) => format!(
                            "{:?} {:?}",
                            p.label,
                            p.lines.first().map(|l| l.text.clone())
                        ),
                        bocr_ordering_models::Slot::Missing { label, kind, .. } =>
                            format!("missing {label} {kind:?}"),
                    })
                    .collect::<Vec<_>>()
            );
        }
    }
    // Too few pages: no estimate.
    let few: Vec<Observation> = observations.into_iter().take(3).collect();
    assert!(completeness(&solve(&few, &[])).is_empty());
}

fn line(text: &str) -> OcrLine {
    OcrLine {
        words: text
            .split_whitespace()
            .map(|word| OcrWord {
                text: word.to_owned(),
                confidence: 90.0,
                bbox: BBox::default(),
            })
            .collect(),
        confidence: 90.0,
        bbox: BBox::default(),
        paragraph: 0,
        block: 0,
        layout_suspect: false,
        cut_end: false,
        cut_start: false,
    }
}

fn unlabeled(id: i64, lines: &[String]) -> Observation {
    Observation {
        id,
        seq: u64::try_from(id).unwrap(),
        session_id: 1,
        still_id: id,
        side: SpreadSide::Single,
        printed_number: None,
        header_text: None,
        body: lines.iter().map(|l| line(l)).collect(),
        quality_score: 0.8,
        grade: QualityGrade::Good,
        occluded: Vec::new(),
        page_size: (0, 0),
        pipeline_version: 0,
    }
}

#[test]
fn shared_boilerplate_and_dialogue_tags_do_not_merge_pages() {
    let book = book();
    // Every chapter opener of a series repeats the same three-line epigraph;
    // dialogue-heavy pages repeat short tags.
    let epigraph = [
        "Of all the harbors on the northern coast, none kept its lamp",
        "burning through the long winter like the one at the edge of",
        "the island, where the keeper waited for the boats to come home.",
    ];
    let tags = [
        "\"Yes,\" he said.",
        "\"No,\" she said quietly.",
        "\"Are you sure?\" he asked.",
    ];
    let distinct: Vec<usize> = (0..book.pages.len())
        .filter(|p| book.pages[*p].lines.len() >= 16)
        .take(12)
        .collect();
    assert_eq!(distinct.len(), 12);
    let bodies: Vec<Vec<String>> = distinct
        .iter()
        .enumerate()
        .map(|(k, physical)| {
            let page = &book.pages[*physical].lines;
            let mut lines: Vec<String> = epigraph.iter().map(|l| (*l).to_owned()).collect();
            for (i, text) in page.iter().take(14).enumerate() {
                lines.push(text.clone());
                if i % 3 == 0 {
                    lines.push(tags[(i / 3 + k) % tags.len()].to_owned());
                }
            }
            lines
        })
        .collect();
    let mut observations = Vec::new();
    for (k, body) in bodies.iter().enumerate() {
        let id = i64::try_from(k).unwrap() * 10 + 1;
        observations.push(unlabeled(id, body));
        // Plus a top crop and a bottom crop of each.
        observations.push(unlabeled(id + 1, &body[..body.len() * 6 / 10]));
        observations.push(unlabeled(id + 2, &body[body.len() / 2..]));
    }
    let clusters = cluster(&observations, &[]);
    for members in &clusters {
        let pages: std::collections::BTreeSet<i64> = members.iter().map(|id| id / 10).collect();
        assert_eq!(pages.len(), 1, "false merge: {members:?}");
    }
    assert_eq!(clusters.len(), 12, "{clusters:?}");
}

#[test]
fn misdetected_spread_does_not_chain_two_numbered_pages() {
    let book = generate_book(&BookSpec::default(), 5);
    let value = |v: u32| {
        book.pages
            .iter()
            .position(|p| p.label == PageLabel::arabic(v))
            .unwrap()
    };
    // 18 and 19 are an OCR digit confusion (8 <-> 9), the loosest label veto.
    let (left, right) = (value(18), value(19));
    assert!(book.pages[left].printed && book.pages[right].printed);
    let observations = whole_shots(&book, &[]);
    let spread_id = 5000;
    let mut spread = crop_page(&book, left, &Crop::whole(99), spread_id, 1_000);
    spread
        .body
        .extend(crop_page(&book, right, &Crop::whole(99), spread_id, 1_000).body);
    spread.printed_number = None;
    let mut with_spread = observations;
    with_spread.push(spread);
    let solved = solve(&with_spread, &[]);
    let page_of = |physical: usize| {
        solved
            .page_of(i64::try_from(physical).unwrap() + 1)
            .unwrap()
            .key
    };
    assert_ne!(page_of(left), page_of(right));
    let labels: Vec<_> = solved.pages().filter_map(|p| p.label).collect();
    assert!(labels.contains(&PageLabel::arabic(18)) && labels.contains(&PageLabel::arabic(19)));
}

/// Debug aid: ordered-overlap distribution of same-page pairs without other
/// evidence vs different-page pairs:
/// `cargo test --release --test partial overlap_stats -- --ignored --nocapture`.
#[test]
#[ignore = "debugging aid"]
fn overlap_stats() {
    use bocr_ordering::{Fingerprint, evidence};
    use std::collections::BTreeMap;
    let mut same: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut different: Vec<(usize, usize)> = Vec::new();
    for seed in 0..4 {
        for spreads in [false, true] {
            let book = generate_book(&BookSpec::default(), seed);
            let scan = simulate_scan(&book, &partial_spec(spreads), seed + 77);
            let prints: Vec<Fingerprint> = scan.observations.iter().map(Fingerprint::new).collect();
            for (i, a) in prints.iter().enumerate() {
                for b in &prints[i + 1..] {
                    if a.still_id == b.still_id {
                        continue;
                    }
                    let overlap = a.ordered_overlap(b);
                    let full = |id: i64| {
                        scan.observations
                            .iter()
                            .find(|o| o.id == id)
                            .unwrap()
                            .body
                            .len()
                            >= 20
                    };
                    if scan.truth[&a.id] == scan.truth[&b.id] {
                        if evidence(a, b).is_none() && full(a.id) && full(b.id) {
                            *same
                                .entry((overlap.words / 5 * 5, overlap.line_words / 5 * 5))
                                .or_default() += 1;
                        }
                    } else {
                        different.push((overlap.words, overlap.line_words));
                    }
                }
            }
        }
    }
    println!("same page without evidence ((words/5*5, line words/5*5) -> pairs): {same:?}");
    let max_words = different.iter().map(|d| d.0).max();
    let max_lines = different.iter().map(|d| d.1).max();
    println!(
        "different pages: {} pairs, max words {max_words:?}, max lines {max_lines:?}",
        different.len()
    );
}

/// Debug aid: split pages of one partial scan with their shots' pairwise
/// evidence: `SEED=0 cargo test --release --test partial dump_splits -- --ignored --nocapture`.
#[test]
#[ignore = "debugging aid"]
fn dump_splits() {
    use bocr_ordering::{Fingerprint, evidence};
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let partial: f64 = std::env::var("PARTIAL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let spec = ScanSpec {
        partial,
        spreads: std::env::var("SPREADS").is_ok(),
        ..ScanSpec::default()
    };
    let book = generate_book(&BookSpec::default(), seed);
    let scan = simulate_scan(&book, &spec, seed + 300);
    let solved = solve(&scan.observations, &[]);
    let eval = evaluate(&book, &scan, &solved);
    println!("{eval:?}");
    for physical in eval.split.iter().take(6) {
        let shots: Vec<_> = scan
            .observations
            .iter()
            .filter(|o| scan.truth[&o.id] == Some(*physical))
            .collect();
        println!(
            "=== page {} ({} shots)",
            book.pages[*physical].label,
            shots.len()
        );
        for o in &shots {
            println!(
                "--- {} rows {:?} lines {} label {:?} page {:?}\n{}",
                o.id,
                o.body
                    .iter()
                    .map(|l| (l.bbox.top - 100) / 40)
                    .collect::<Vec<_>>(),
                o.body.len(),
                o.printed_number.as_ref().map(|n| n.label.to_string()),
                solved.page_of(o.id).map(|p| p.key),
                o.body_text()
            );
        }
        let alone: Vec<_> = shots.iter().map(|o| (*o).clone()).collect();
        println!("clustered alone: {:?}", bocr_ordering::cluster(&alone, &[]));
        for (i, a) in shots.iter().enumerate() {
            for b in &shots[i + 1..] {
                let (fa, fb) = (Fingerprint::new(a), Fingerprint::new(b));
                println!(
                    "{} vs {}: overlap {:?} evidence {:?}",
                    a.id,
                    b.id,
                    fa.ordered_overlap(&fb),
                    evidence(&fa, &fb)
                );
            }
        }
    }
}
