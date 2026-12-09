//! Solver speed. The time budgets are asserted in release builds only:
//! `cargo test --release -p bocr_ordering --test perf -- --nocapture`.

use std::time::{Duration, Instant};

use bocr_ordering::solve;
use bocr_ordering::testing::{BookSpec, ScanSpec, generate_book, simulate_scan};
use bocr_ordering_models::Observation;

fn observations(count: usize) -> Vec<Observation> {
    observations_with(count, 0.0)
}

/// `count` observations of a 1200-page book; `partial` of the pages are
/// captured as 2-3 partial shots.
fn observations_with(count: usize, partial: f64) -> Vec<Observation> {
    let book = generate_book(
        &BookSpec {
            roman_pages: 12,
            arabic_pages: 1200,
            chapters: 30,
            blank_before_chapter: 0.2,
        },
        1,
    );
    let scan = simulate_scan(
        &book,
        &ScanSpec {
            repeat: 0.5,
            junk: 0.01,
            partial,
            ..ScanSpec::default()
        },
        2,
    );
    assert!(
        scan.observations.len() >= count,
        "{}",
        scan.observations.len()
    );
    scan.observations.into_iter().take(count).collect()
}

fn best_of(runs: usize, observations: &[Observation]) -> Duration {
    (0..runs)
        .map(|_| {
            let start = Instant::now();
            let book = solve(observations, &[]);
            let elapsed = start.elapsed();
            assert!(book.pages().count() > 0);
            elapsed
        })
        .min()
        .unwrap_or_default()
}

#[test]
fn solves_800_observations_within_budget() {
    let observations = observations(800);
    let elapsed = best_of(5, &observations);
    println!("solve(800 observations): {elapsed:?}");
    if !cfg!(debug_assertions) {
        assert!(elapsed < Duration::from_millis(50), "{elapsed:?}");
    }
}

#[test]
fn solves_800_partial_observations_within_budget() {
    let observations = observations_with(800, 1.0);
    let elapsed = best_of(5, &observations);
    println!("solve(800 observations, all partial shots): {elapsed:?}");
    // More alignment work per page (2-3 overlapping shots, no identical
    // line counts): a looser budget.
    if !cfg!(debug_assertions) {
        assert!(elapsed < Duration::from_millis(100), "{elapsed:?}");
    }
}

/// Coverage of one page (live scan feedback after every shot) is cheap:
/// every page of a book whose pages were shot with a hand on them (each
/// with page sizes, occluded areas and cut lines to map).
#[test]
fn page_coverage_within_budget() {
    let book = generate_book(&BookSpec::default(), 3);
    let scan = simulate_scan(
        &book,
        &ScanSpec {
            hands: 1.0,
            ..ScanSpec::default()
        },
        4,
    );
    let solved = solve(&scan.observations, &[]);
    let pages: Vec<_> = solved.pages().collect();
    let start = Instant::now();
    for page in &pages {
        let coverage = bocr_ordering::page_coverage(page, &scan.observations, None);
        assert!(page.members.contains(&coverage.reference));
    }
    let per_page = start.elapsed() / u32::try_from(pages.len()).unwrap();
    println!(
        "page_coverage: {per_page:?} per page ({} pages)",
        pages.len()
    );
    if !cfg!(debug_assertions) {
        assert!(per_page < Duration::from_millis(1), "{per_page:?}");
    }
}

#[test]
fn handles_1500_observations() {
    let observations = observations(1500);
    let elapsed = best_of(1, &observations);
    println!("solve(1500 observations): {elapsed:?}");
}

/// Debug aid: time of the solver's stages:
/// `cargo test --release --test perf stages -- --ignored --nocapture`.
#[test]
#[ignore = "debugging aid"]
fn stages() {
    let observations = observations(800);
    let runs = 10;
    let time = |f: &mut dyn FnMut()| {
        let start = Instant::now();
        for _ in 0..runs {
            f();
        }
        start.elapsed() / runs
    };
    let fingerprints = time(&mut || {
        let prints: Vec<bocr_ordering::Fingerprint> = observations
            .iter()
            .map(bocr_ordering::Fingerprint::new)
            .collect();
        assert!(!prints.is_empty());
    });
    println!("fingerprints: {fingerprints:?}");
    let mut clusters = Vec::new();
    let cluster = time(&mut || clusters = bocr_ordering::cluster(&observations, &[]));
    println!("cluster (incl. fingerprints): {cluster:?}");
    let groups: Vec<Vec<&Observation>> = clusters
        .iter()
        .map(|members| {
            members
                .iter()
                .map(|id| observations.iter().find(|o| o.id == *id).unwrap())
                .collect()
        })
        .collect();
    let fuse = time(&mut || {
        for shots in &groups {
            let _ = bocr_ordering::fuse(shots, shots[0].id);
        }
    });
    println!("fuse: {fuse:?}");
    let solve = time(&mut || {
        let _ = solve(&observations, &[]);
    });
    println!("solve: {solve:?}");
}

#[test]
#[ignore = "profiling aid"]
fn profile_solve_loop() {
    let observations = observations(800);
    for _ in 0..60 {
        assert!(solve(&observations, &[]).pages().count() > 0);
    }
}
