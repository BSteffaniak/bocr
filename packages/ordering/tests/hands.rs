//! Hand-on-page captures: the user rests a hand on the page, captures,
//! moves the hand onto the part already captured and captures again. Every
//! shot misses different words and lines; together they show the page.

use bocr_ordering::testing::{
    Book, BookSpec, Crop, Framing, Hand, Recall, ScanSpec, TruePage, crop_page, evaluate,
    generate_book, hand_layouts, hand_shot, line_recall, perturb, simulate_scan,
};
use bocr_ordering::{page_coverage, page_text_clean, solve};
use bocr_ordering_models::{Observation, PageRegion};

/// Totals over a sweep of books.
#[derive(Debug, Default)]
struct Totals {
    captured: usize,
    pages: usize,
    split: usize,
    impure: usize,
    lost: usize,
    recall: Recall,
    not_clean: usize,
}

fn sweep(spreads: bool, hands: f64, seeds: u64, offset: u64) -> Totals {
    let mut totals = Totals::default();
    for seed in 0..seeds {
        let book = generate_book(&BookSpec::default(), seed);
        let spec = ScanSpec {
            spreads,
            hands,
            ..ScanSpec::default()
        };
        let mut scan = simulate_scan(&book, &spec, seed + offset);
        perturb(&mut scan, seed ^ 0x5eed, 0.0, 0.1);
        let solved = solve(&scan.observations, &[]);
        let eval = evaluate(&book, &scan, &solved);
        let recall = line_recall(&book, &scan, &solved);
        totals.captured += eval.captured;
        totals.pages += eval.pages;
        totals.split += eval.split.len();
        totals.impure += eval.impure.len();
        totals.lost += eval.lost.len();
        totals.recall.lines += recall.lines;
        totals.recall.found += recall.found;
        totals.recall.ordered += recall.ordered;
        totals.recall.spurious += recall.spurious;
        totals.not_clean += solved
            .pages()
            .filter(|page| page.lines.iter().any(|l| l.cut_start || l.cut_end))
            .count();
    }
    println!(
        "hands {hands} spreads {spreads}: {} captured pages -> {} slots; split {}, impure {}, \
         lost {}; lines {} found {:.4} ordered {:.4} spurious {}; pages with cut lines {}",
        totals.captured,
        totals.pages,
        totals.split,
        totals.impure,
        totals.lost,
        totals.recall.lines,
        totals.recall.found_ratio(),
        totals.recall.ordered_ratio(),
        totals.recall.spurious,
        totals.not_clean,
    );
    totals
}

/// Never a false merge or a lost page; a split only for a short page
/// (chapter opener) whose shots' hands left too little shared text
/// (well under 1%); nearly every line recovered.
fn assert_hands_sound(totals: &Totals) {
    assert_eq!(totals.impure, 0, "{totals:?}");
    assert_eq!(totals.lost, 0, "{totals:?}");
    assert!(totals.split * 100 <= totals.captured, "{totals:?}");
    assert!(totals.recall.found_ratio() >= 0.98, "{totals:?}");
    assert!(totals.recall.ordered_ratio() >= 0.98, "{totals:?}");
}

/// Every page shot 2-3 times with a hand on it (random layouts and
/// framings, OCR noise, misread numbers, duplicates, skips, backtracking),
/// single pages: one slot per page, never a false merge, the full text.
#[test]
fn every_page_under_a_hand_single_pages() {
    let totals = sweep(false, 1.0, 10, 700);
    assert_hands_sound(&totals);
}

/// As above, spreads.
#[test]
fn every_page_under_a_hand_spreads() {
    let totals = sweep(true, 1.0, 10, 800);
    assert_hands_sound(&totals);
}

/// Half the pages shot with a hand, half whole.
#[test]
fn mixed_hand_and_whole_shots() {
    let totals = sweep(true, 0.5, 10, 900);
    assert_hands_sound(&totals);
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

/// Physical index of a full (not chapter-opener) page.
fn full_page(book: &Book, from: usize) -> usize {
    (from..book.pages.len())
        .find(|p| book.pages[*p].printed && book.pages[*p].lines.len() >= 24)
        .unwrap()
}

/// Clean whole shots of every page except `skip`, ids from 1.
fn whole_shots(book: &Book, skip: usize) -> Vec<Observation> {
    (0..book.pages.len())
        .filter(|p| *p != skip && !book.pages[*p].blank)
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

/// Clean shots of `page` with `hands`, ids from 1000, captured after
/// everything else, each framed a little differently.
fn hand_shots(page: &TruePage, hands: &[Hand]) -> Vec<Observation> {
    hands
        .iter()
        .enumerate()
        .map(|(index, hand)| {
            let offset = f32::from(u8::try_from(index).unwrap()) * 25.0;
            let mut shot = hand_shot(
                page,
                hand,
                Framing {
                    dx: offset,
                    dy: -offset,
                    scale: 1.0 + offset / 500.0,
                },
                None,
            );
            shot.id = 1000 + i64::try_from(index).unwrap();
            shot.seq = 1000 + u64::try_from(index).unwrap();
            shot.still_id = shot.id;
            shot
        })
        .collect()
}

/// Every layout of [`hand_layouts`]: the page's shots form one page whose
/// fused text is the whole page, clean and done.
#[test]
fn hand_layouts_fuse_into_the_whole_page() {
    let book = book();
    let target = full_page(&book, 10);
    let page = &book.pages[target];
    for layout in hand_layouts(page.lines.len()) {
        let mut observations = whole_shots(&book, target);
        let shots = hand_shots(page, &layout);
        let ids: Vec<i64> = shots.iter().map(|o| o.id).collect();
        observations.extend(shots);
        let solved = solve(&observations, &[]);
        let slot = solved.page_of(ids[0]).unwrap();
        assert_eq!(slot.members, ids, "{layout:?}");
        let texts: Vec<&str> = slot.lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, page.lines, "{layout:?}");
        assert!(page_text_clean(slot), "{layout:?}");
        let coverage = page_coverage(slot, &observations, None);
        assert!(coverage.done, "{layout:?} {coverage:?}");
        assert!(coverage.missing.is_empty(), "{layout:?} {coverage:?}");
        assert_eq!(coverage.reference, *ids.last().unwrap());
    }
}

/// One shot with a hand on the left of the lower lines: the page is not
/// done, and the missing area is where the hand is in that shot.
#[test]
fn coverage_shows_the_area_under_the_hand() {
    let book = book();
    let target = full_page(&book, 10);
    let page = &book.pages[target];
    let lines = page.lines.len();
    let hand = Hand {
        top: lines / 2,
        bottom: lines,
        left: 0,
        right: 24,
    };
    let mut observations = whole_shots(&book, target);
    let shots = hand_shots(page, &[hand]);
    let id = shots[0].id;
    let (width, height) = shots[0].page_size;
    let occluded = shots[0].occluded[0];
    observations.extend(shots);
    let solved = solve(&observations, &[]);
    let slot = solved.page_of(id).unwrap();
    assert!(!page_text_clean(slot));
    let coverage = page_coverage(slot, &observations, None);
    println!("{coverage:?}");
    assert!(!coverage.done);
    assert_eq!(coverage.reference, id);
    assert_eq!(coverage.where_missing.first(), Some(&PageRegion::Left));
    // Every missing area lies within the hand's box (normalized; a cut
    // line's band reaches to its first visible word, past the hand's edge
    // when a long word straddled it).
    let (w, h) = (f64::from(width), f64::from(height));
    for rect in &coverage.missing {
        assert!(
            f64::from(rect.x0) >= f64::from(occluded.left) / w - 0.02,
            "{rect:?}"
        );
        assert!(
            f64::from(rect.x1) <= f64::from(occluded.right) / w + 0.2
                && f64::from(rect.x0 + rect.x1) / 2.0 <= f64::from(occluded.right) / w,
            "{rect:?}"
        );
        assert!(
            f64::from(rect.y0) >= f64::from(occluded.top) / h - 0.04,
            "{rect:?}"
        );
        assert!(
            f64::from(rect.y1) <= f64::from(occluded.bottom) / h + 0.02,
            "{rect:?}"
        );
    }
    // The missing areas cover the hand's text rows.
    let covered: f32 = coverage.missing.iter().map(|r| r.height()).sum();
    let rows = f32::from(u16::try_from(lines - lines / 2).unwrap()) * 40.0;
    assert!(
        covered >= 0.8 * rows / f32::from(u16::try_from(height).unwrap()),
        "{coverage:?}"
    );

    // A second shot with the hand moved to the right completes the page.
    let second = hand_shots(
        page,
        &[
            hand,
            Hand {
                top: lines / 2,
                bottom: lines,
                left: 40,
                right: usize::MAX,
            },
        ],
    );
    observations.push(second[1].clone());
    let solved = solve(&observations, &[]);
    let slot = solved.page_of(id).unwrap();
    let coverage = page_coverage(slot, &observations, None);
    assert!(coverage.done, "{coverage:?}");
    assert_eq!(coverage.reference, second[1].id);
}

/// The same hand in every shot: the lines under it stay cut (and so not
/// done), and an arm across the last lines in every shot leaves them
/// missing.
#[test]
fn lines_hidden_in_every_shot_stay_missing() {
    let book = book();
    let target = full_page(&book, 10);
    let page = &book.pages[target];
    let lines = page.lines.len();
    let hand = Hand {
        top: 4,
        bottom: 10,
        left: 0,
        right: 20,
    };
    let mut observations = whole_shots(&book, target);
    let shots = hand_shots(page, &[hand, hand]);
    let ids: Vec<i64> = shots.iter().map(|o| o.id).collect();
    observations.extend(shots);
    let solved = solve(&observations, &[]);
    let slot = solved.page_of(ids[0]).unwrap();
    assert_eq!(slot.members, ids);
    assert!(slot.lines[4..10].iter().all(|l| l.cut_start && !l.cut_end));
    assert!(!page_text_clean(slot));
    let coverage = page_coverage(slot, &observations, None);
    assert!(!coverage.done);
    assert_eq!(coverage.where_missing.first(), Some(&PageRegion::Left));

    // An arm across the middle lines in both shots: those lines are absent
    // from every shot, and the band they were in is missing.
    let arm = Hand {
        top: 12,
        bottom: 15,
        left: 0,
        right: usize::MAX,
    };
    let mut observations = whole_shots(&book, target);
    let shots = hand_shots(page, &[arm, arm]);
    let ids: Vec<i64> = shots.iter().map(|o| o.id).collect();
    observations.extend(shots);
    let solved = solve(&observations, &[]);
    let slot = solved.page_of(ids[0]).unwrap();
    assert_eq!(slot.lines.len(), lines - 3);
    assert!(page_text_clean(slot));
    let coverage = page_coverage(slot, &observations, None);
    println!("{coverage:?}");
    assert!(!coverage.done);
    assert_eq!(coverage.where_missing, [PageRegion::Middle]);
    let band = coverage.missing.iter().map(|r| r.height()).sum::<f32>();
    let (_, height) = observations.last().unwrap().page_size;
    assert!(
        band >= 2.5 * 40.0 / f32::from(u16::try_from(height).unwrap()),
        "{coverage:?}"
    );
}

/// Fingers over the middle of lines: OCR reads each line as two (left part
/// cut at its end, right part cut at its start). Alone, the shot still has
/// one line per printed line, each with its middle unseen (cut), and the
/// page is not done; with a shot that saw the middle, every line is whole
/// and the page done, whichever shot is the base.
#[test]
fn line_parts_around_fingers_join_their_line() {
    let book = book();
    let target = full_page(&book, 10);
    let page = &book.pages[target];
    let lines = page.lines.len();
    let fingers = Hand {
        top: lines / 2,
        bottom: lines,
        left: 20,
        right: 40,
    };
    let mut observations = whole_shots(&book, target);
    let shots = hand_shots(page, &[fingers]);
    let pieces = shots[0].body.len();
    assert!(pieces > lines, "{pieces} pieces for {lines} lines");
    observations.extend(shots);
    let solved = solve(&observations, &[]);
    let slot = solved.page_of(1000).unwrap();
    assert_eq!(slot.lines.len(), lines, "{:#?}", slot.lines);
    assert!(
        slot.lines[lines / 2..].iter().all(|l| l.cut_end),
        "{:#?}",
        slot.lines
    );
    let coverage = page_coverage(slot, &observations, None);
    assert!(!coverage.done);
    assert!(
        coverage.where_missing.contains(&PageRegion::Bottom),
        "{coverage:?}"
    );

    for quality in [0.95, 0.5] {
        let mut observations = whole_shots(&book, target);
        let mut shots = hand_shots(
            page,
            &[
                fingers,
                Hand {
                    top: 0,
                    bottom: lines / 2,
                    left: 0,
                    right: 20,
                },
            ],
        );
        shots[0].quality_score = quality;
        observations.extend(shots);
        let solved = solve(&observations, &[]);
        let slot = solved.page_of(1000).unwrap();
        let texts: Vec<&str> = slot.lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, page.lines, "quality {quality}");
        let coverage = page_coverage(slot, &observations, None);
        assert!(coverage.done, "{coverage:?}");
    }
}

/// A line every shot reads the same wrong way although they all saw it
/// clearly (no hand over it): two such shots and it is "seen but
/// unreadable" — listed, not shaded, and the page is done; with one shot it
/// is shaded (another shot may read it).
#[test]
fn lines_seen_clearly_but_unreadable_do_not_block_done() {
    let book = book();
    let target = full_page(&book, 10);
    let page = &book.pages[target];
    let nothing = Hand {
        top: 0,
        bottom: 0,
        left: 0,
        right: 0,
    };
    let smudge = |shot: &mut Observation| {
        for word in &mut shot.body[5].words {
            word.text = "tl1e".to_owned();
            word.confidence = 40.0;
        }
        shot.occluded.clear();
    };
    let mut observations = whole_shots(&book, target);
    let mut shots = hand_shots(page, &[nothing, nothing]);
    for shot in &mut shots {
        smudge(shot);
    }
    observations.push(shots[0].clone());
    let solved = solve(&observations, &[]);
    let slot = solved.page_of(shots[0].id).unwrap();
    assert!(slot.lines[5].suspect);
    let coverage = page_coverage(slot, &observations, None);
    assert!(!coverage.done, "{coverage:?}");
    assert!(coverage.unreadable_lines.is_empty());
    assert!(!coverage.missing.is_empty());

    observations.push(shots[1].clone());
    let solved = solve(&observations, &[]);
    let slot = solved.page_of(shots[0].id).unwrap();
    let coverage = page_coverage(slot, &observations, None);
    assert!(coverage.done, "{coverage:?}");
    assert_eq!(coverage.unreadable_lines, [5]);
    assert!(coverage.missing.is_empty(), "{coverage:?}");
}
