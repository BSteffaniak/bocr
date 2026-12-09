//! End-to-end accuracy on synthetic books and scans.

use bocr_ordering::solve;
use bocr_ordering::testing::{BookSpec, ScanSpec, evaluate, generate_book, simulate_scan};

fn run(book_seed: u64, scan_seed: u64, scan: &ScanSpec) -> bocr_ordering::testing::Evaluation {
    let book = generate_book(&BookSpec::default(), book_seed);
    let scan_result = simulate_scan(&book, scan, scan_seed);
    let solved = solve(&scan_result.observations, &[]);
    evaluate(&book, &scan_result, &solved)
}

#[test]
fn default_spread_scans_are_solved() {
    let mut failures = Vec::new();
    for seed in 0..40 {
        let eval = run(seed, seed + 100, &ScanSpec::default());
        if !eval.is_perfect() {
            failures.push((seed, eval));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn default_single_page_scans_are_solved() {
    let spec = ScanSpec {
        spreads: false,
        ..ScanSpec::default()
    };
    let mut failures = Vec::new();
    for seed in 0..40 {
        let eval = run(seed, seed + 200, &spec);
        if !eval.is_perfect() {
            failures.push((seed, eval));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Debug helper: `SEED=3 SINGLE=1 cargo test -p bocr_ordering --test synthetic dump -- --ignored --nocapture`.
#[test]
#[ignore = "debugging aid"]
fn dump() {
    let seed: u64 = std::env::var("SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let single = std::env::var("SINGLE").is_ok();
    let spec = ScanSpec {
        spreads: !single,
        ..ScanSpec::default()
    };
    dump_case(
        &BookSpec::default(),
        &spec,
        seed,
        seed + if single { 200 } else { 100 },
        0.0,
        0.0,
    );
}

#[allow(clippy::too_many_lines)]
fn dump_case(
    book_spec: &BookSpec,
    spec: &ScanSpec,
    book_seed: u64,
    scan_seed: u64,
    drop: f64,
    dup: f64,
) {
    let book = generate_book(book_spec, book_seed);
    let mut scan = simulate_scan(&book, spec, scan_seed);
    bocr_ordering::testing::perturb(&mut scan, scan_seed ^ 0xabc, drop, dup);
    for obs in &scan.observations {
        let truth = scan.truth[&obs.id];
        println!(
            "obs {} seq {} still {} side {:?} truth {:?} read {:?} misread {}",
            obs.id,
            obs.seq,
            obs.still_id,
            obs.side,
            truth.map(|p| book.pages[p].label.to_string()),
            obs.printed_number
                .as_ref()
                .map(|n| (n.label.to_string(), n.confidence)),
            scan.misread.contains(&obs.id)
        );
    }
    let solved = solve(&scan.observations, &[]);
    for slot in &solved.slots {
        match slot {
            bocr_ordering_models::Slot::Page(p) => {
                let truths: Vec<_> = p
                    .members
                    .iter()
                    .map(|id| scan.truth[id].map(|t| book.pages[t].label.to_string()))
                    .collect();
                println!(
                    "PAGE key {} label {:?} inferred {} {:?} conf {:.2} truth {:?}",
                    p.key,
                    p.label.map(|l| l.to_string()),
                    p.label_inferred,
                    p.placement,
                    p.confidence,
                    truths
                );
            }
            bocr_ordering_models::Slot::Missing { label, kind, .. } => {
                println!("MISSING {label} {kind:?}");
            }
        }
    }
    let eval = evaluate(&book, &scan, &solved);
    for physical in &eval.split {
        let shots: Vec<_> = scan
            .observations
            .iter()
            .filter(|o| scan.truth[&o.id] == Some(*physical))
            .collect();
        for (i, a) in shots.iter().enumerate() {
            for b in &shots[i + 1..] {
                let (fa, fb) = (
                    bocr_ordering::Fingerprint::new(a),
                    bocr_ordering::Fingerprint::new(b),
                );
                println!(
                    "SPLIT {physical}: {} vs {}: sim {:.2} j5 {:.2} lens {}/{} evidence {:?} overlap {:?}",
                    a.id,
                    b.id,
                    fa.similarity(&fb),
                    fa.jaccard5(&fb),
                    fa.shingles5.len(),
                    fb.shingles5.len(),
                    bocr_ordering::evidence(&fa, &fb),
                    fa.ordered_overlap(&fb)
                );
            }
        }
        for o in &shots {
            println!("--- {} lines {}\n{}", o.id, o.body.len(), o.body_text());
        }
    }
    println!("{eval:#?}");
}

/// Debug helper for proptest failures:
/// `BOOK="roman arabic chapters blank" SCAN="spreads skip backtrack repeat noise drop_lines misread junk one_side partial"
/// BSEED=.. SSEED=.. DROP=.. cargo test --test synthetic dump_env -- --ignored --nocapture`.
#[test]
#[ignore = "debugging aid"]
fn dump_env() {
    let floats = |name: &str| -> Vec<f64> {
        std::env::var(name)
            .unwrap_or_default()
            .split_whitespace()
            .map(|v| {
                if v == "true" {
                    1.0
                } else if v == "false" {
                    0.0
                } else {
                    v.parse().unwrap()
                }
            })
            .collect()
    };
    let int = |name: &str| -> u64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    };
    let b = floats("BOOK");
    let s = floats("SCAN");
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let book = BookSpec {
        roman_pages: b[0] as u32,
        arabic_pages: b[1] as u32,
        chapters: b[2] as u32,
        blank_before_chapter: b[3],
    };
    let scan = ScanSpec {
        spreads: s[0] > 0.5,
        skip: s[1],
        backtrack: s[2],
        repeat: s[3],
        noise: s[4],
        drop_lines: s[5],
        misread: s[6],
        junk: s[7],
        one_side: s[8],
        partial: s.get(9).copied().unwrap_or(0.0),
        hands: s.get(10).copied().unwrap_or(0.0),
    };
    let drop = std::env::var("DROP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let dup = std::env::var("DUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    dump_case(&book, &scan, int("BSEED"), int("SSEED"), drop, dup);
}
