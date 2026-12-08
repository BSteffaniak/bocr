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
    let start = Instant::now();
    let prints: Vec<bocr_ordering::Fingerprint> = observations
        .iter()
        .map(bocr_ordering::Fingerprint::new)
        .collect();
    println!("fingerprints: {:?}", start.elapsed());
    let start = Instant::now();
    let clusters = bocr_ordering::cluster(&observations, &[]);
    println!("cluster (incl. fingerprints): {:?}", start.elapsed());
    let start = Instant::now();
    for members in &clusters {
        let shots: Vec<&Observation> = members
            .iter()
            .map(|id| observations.iter().find(|o| o.id == *id).unwrap())
            .collect();
        let _ = bocr_ordering::fuse(&shots, shots[0].id);
    }
    println!("fuse: {:?}", start.elapsed());
    assert!(!prints.is_empty());
}
