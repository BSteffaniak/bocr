//! Property tests: random books, random scanning behavior, shuffles,
//! duplicated and dropped captures.

use bocr_ordering::solve;
use bocr_ordering::testing::{
    BookSpec, Rng, ScanSpec, evaluate, generate_book, perturb, simulate_scan,
};
use proptest::prelude::*;
use proptest::test_runner::RngSeed;

fn book_spec() -> impl Strategy<Value = BookSpec> {
    (0_u32..10, 20_u32..120, 1_u32..8, 0.0_f64..0.5).prop_map(
        |(roman_pages, arabic_pages, chapters, blank_before_chapter)| BookSpec {
            roman_pages,
            arabic_pages,
            chapters,
            blank_before_chapter,
        },
    )
}

fn scan_spec() -> impl Strategy<Value = ScanSpec> {
    (
        any::<bool>(),
        0.0_f64..0.3,
        0.0_f64..0.25,
        0.0_f64..0.5,
        0.0_f64..0.06,
        0.0_f64..0.2,
        0.0_f64..0.05,
        0.0_f64..0.1,
    )
        .prop_map(
            |(spreads, skip, backtrack, repeat, noise, drop_lines, misread, one_side)| ScanSpec {
                spreads,
                skip,
                backtrack,
                repeat,
                noise,
                drop_lines,
                misread,
                junk: 0.0,
                one_side,
                partial: 0.0,
                hands: 0.0,
            },
        )
}

fn shuffled<T: Clone>(items: &[T], seed: u64) -> Vec<T> {
    let mut rng = Rng::new(seed);
    let mut out = items.to_vec();
    for i in (1..out.len()).rev() {
        out.swap(i, rng.below(i + 1));
    }
    out
}

/// Cases per property (`PROPTEST_CASES` overrides the default of 128).
fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128)
}

/// Fixed seed (`PROPTEST_SEED` overrides) so the suite is reproducible; no
/// failure persistence files.
fn config() -> ProptestConfig {
    let seed = std::env::var("PROPTEST_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x00b0_c0de);
    ProptestConfig {
        cases: cases(),
        rng_seed: RngSeed::Fixed(seed),
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

proptest! {
    #![proptest_config(config())]

    /// (a) every captured page appears exactly once, (b) labeled pages are in
    /// order, (c) uncaptured numbered pages are reported missing, (d)
    /// duplicates never create extra pages, (e) the result is deterministic
    /// and independent of input order.
    #[test]
    fn solves_random_scans(
        book in book_spec(),
        scan in scan_spec(),
        book_seed in any::<u64>(),
        scan_seed in any::<u64>(),
        drop in 0.0_f64..0.15,
        duplicate in 0.0_f64..0.3,
    ) {
        let book = generate_book(&book, book_seed);
        let mut captured = simulate_scan(&book, &scan, scan_seed);
        perturb(&mut captured, scan_seed ^ 0xabc, drop, duplicate);
        let solved = solve(&captured.observations, &[]);
        let eval = evaluate(&book, &captured, &solved);
        prop_assert!(eval.impure.is_empty(), "impure: {:?}", eval);
        prop_assert!(eval.split.is_empty(), "split: {:?}", eval);
        prop_assert!(eval.lost.is_empty(), "lost: {:?}", eval);
        prop_assert_eq!(eval.pages, eval.captured + eval.misread_extra_pages, "extra pages: {:?}", eval);
        prop_assert!(eval.order_errors.is_empty(), "order: {:?}", eval);
        prop_assert!(eval.unreported_missing.is_empty(), "missing: {:?}", eval);
        prop_assert!(eval.false_missing.is_empty(), "false missing: {:?}", eval);
        prop_assert!(eval.gap_errors.is_empty(), "gaps: {:?}", eval);

        prop_assert_eq!(&solve(&captured.observations, &[]), &solved);
        let permuted = shuffled(&captured.observations, scan_seed);
        prop_assert_eq!(&solve(&permuted, &[]), &solved);
    }

    /// Junk captures (random text, no number) stay separate pages and never
    /// disturb identity or order.
    #[test]
    fn junk_never_merges(
        book in book_spec(),
        scan in scan_spec(),
        book_seed in any::<u64>(),
        scan_seed in any::<u64>(),
    ) {
        let book = generate_book(&book, book_seed);
        let captured = simulate_scan(&book, &ScanSpec { junk: 0.08, ..scan }, scan_seed);
        let junk = captured.truth.values().filter(|truth| truth.is_none()).count();
        let solved = solve(&captured.observations, &[]);
        let eval = evaluate(&book, &captured, &solved);
        prop_assert!(eval.impure.is_empty(), "impure: {:?}", eval);
        prop_assert!(eval.split.is_empty(), "split: {:?}", eval);
        prop_assert!(eval.lost.is_empty(), "lost: {:?}", eval);
        // Junk with nothing readable is set aside (no page); only junk is.
        prop_assert!(
            solved
                .unplaced
                .iter()
                .all(|id| captured.truth.get(id).is_some_and(Option::is_none)),
            "a book page was set aside: {:?}",
            solved.unplaced
        );
        prop_assert_eq!(
            eval.pages,
            eval.captured + junk - solved.unplaced.len() + eval.misread_extra_pages,
            "pages: {:?}",
            eval
        );
        prop_assert!(eval.order_errors.is_empty(), "order: {:?}", eval);
    }
}

/// Heavier page-number misreads (5-12% of reads): identity is always exact;
/// order and gap errors stay rare (a misread that fits the capture sequence
/// better than the true number can win).
#[test]
fn heavy_misreads_rarely_disturb_order() {
    let runs: u64 = std::env::var("HEAVY_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let mut rng = Rng::new(42);
    let mut imperfect = Vec::new();
    let mut misread_splits = 0;
    for run in 0..runs {
        let book = generate_book(
            &BookSpec {
                roman_pages: u32::try_from(rng.below(10)).unwrap(),
                arabic_pages: 20 + u32::try_from(rng.below(100)).unwrap(),
                chapters: 1 + u32::try_from(rng.below(7)).unwrap(),
                blank_before_chapter: rng.unit() * 0.5,
            },
            rng.next_u64(),
        );
        let spec = ScanSpec {
            spreads: rng.chance(0.5),
            skip: rng.unit() * 0.3,
            backtrack: rng.unit() * 0.25,
            repeat: rng.unit() * 0.5,
            noise: rng.unit() * 0.06,
            drop_lines: rng.unit() * 0.2,
            misread: 0.05 + rng.unit() * 0.07,
            junk: 0.0,
            one_side: rng.unit() * 0.1,
            partial: 0.0,
            hands: 0.0,
        };
        let scan = simulate_scan(&book, &spec, rng.next_u64());
        let eval = evaluate(&book, &scan, &solve(&scan.observations, &[]));
        assert!(
            eval.impure.is_empty() && eval.split.is_empty() && eval.lost.is_empty(),
            "run {run}: {eval:?}"
        );
        assert_eq!(
            eval.pages,
            eval.captured + eval.misread_extra_pages,
            "run {run}"
        );
        misread_splits += eval.misread_extra_pages;
        if !eval.is_perfect() {
            imperfect.push((run, eval));
        }
    }
    println!(
        "heavy misreads: {}/{runs} scans with an order or gap error, {misread_splits} extra pages from vetoed misread shots",
        imperfect.len()
    );
    assert!(
        imperfect.len() * 50 <= usize::try_from(runs).unwrap(),
        "{imperfect:#?}"
    );
}
