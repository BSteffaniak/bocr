//! Scenario tests: overrides, fusion, label correction, fallbacks, gaps and
//! issues.

use bocr_ocr_models::{
    BBox, HorizontalPosition, MarginPosition, OcrLine, OcrWord, PageLabel, PrintedPageNumber,
    QualityGrade,
};
use bocr_ordering::testing::{Book, BookSpec, Scan, ScanSpec, generate_book, simulate_scan};
use bocr_ordering::{Fingerprint, continuity, same_page_score, solve};
use bocr_ordering_models::{
    Issue, MissingKind, Observation, ObservationId, OrderOverride, OrderedBook, OverrideKind,
    PageSlot, Placement, Slot, SpreadSide,
};

fn clean_spec(spreads: bool) -> ScanSpec {
    ScanSpec {
        spreads,
        skip: 0.0,
        backtrack: 0.0,
        repeat: 0.0,
        noise: 0.0,
        drop_lines: 0.0,
        misread: 0.0,
        junk: 0.0,
        one_side: 0.0,
        partial: 0.0,
        hands: 0.0,
    }
}

fn clean_book(spreads: bool) -> (Book, Scan) {
    let book = generate_book(
        &BookSpec {
            roman_pages: 0,
            arabic_pages: 30,
            chapters: 2,
            blank_before_chapter: 0.0,
        },
        11,
    );
    let mut scan = simulate_scan(&book, &clean_spec(spreads), 5);
    // Every printed number is read.
    for obs in &mut scan.observations {
        let page = &book.pages[scan.truth[&obs.id].unwrap()];
        if page.printed && obs.printed_number.is_none() {
            obs.printed_number = Some(number(page.label.value, 0.9));
        }
    }
    (book, scan)
}

/// First observation of the page with arabic label `value`.
fn obs_of(book: &Book, scan: &Scan, value: u32) -> ObservationId {
    let physical = book
        .pages
        .iter()
        .position(|p| p.label == PageLabel::arabic(value))
        .unwrap();
    scan.observations
        .iter()
        .find(|o| scan.truth[&o.id] == Some(physical))
        .unwrap()
        .id
}

fn labels(book: &OrderedBook) -> Vec<Option<u32>> {
    book.pages().map(|p| p.label.map(|l| l.value)).collect()
}

fn page(book: &OrderedBook, observation: ObservationId) -> &PageSlot {
    book.page_of(observation).unwrap()
}

fn position(book: &OrderedBook, observation: ObservationId) -> usize {
    book.pages()
        .position(|p| p.members.contains(&observation))
        .unwrap()
}

fn ov(id: i64, kind: OverrideKind) -> OrderOverride {
    OrderOverride { id, kind }
}

fn line(text: &str, confidence: f32) -> OcrLine {
    OcrLine {
        words: text
            .split_whitespace()
            .map(|word| OcrWord {
                text: word.to_owned(),
                confidence,
                bbox: BBox::default(),
            })
            .collect(),
        confidence,
        bbox: BBox::default(),
        paragraph: 0,
        block: 0,
        layout_suspect: false,
        cut_end: false,
        cut_start: false,
    }
}

fn number(value: u32, confidence: f32) -> PrintedPageNumber {
    PrintedPageNumber {
        label: PageLabel::arabic(value),
        raw: value.to_string(),
        confidence,
        position: MarginPosition::Footer,
        horizontal: HorizontalPosition::Center,
    }
}

fn manual(id: i64, side: SpreadSide, still: i64, label: Option<u32>, text: &str) -> Observation {
    Observation {
        id,
        seq: u64::try_from(id).unwrap(),
        session_id: 1,
        still_id: still,
        side,
        printed_number: label.map(|value| number(value, 0.9)),
        header_text: None,
        body: text.lines().map(|l| line(l, 90.0)).collect(),
        quality_score: 0.9,
        grade: QualityGrade::Good,
        occluded: Vec::new(),
        page_size: (0, 0),
        pipeline_version: 0,
    }
}

const PAGE_A: &str = "the harbor lay quiet under a grey sky that morning\n\
    and the keeper walked slowly along the stone wall toward\n\
    the lamp room where the old clock still kept its time\n\
    nobody had spoken of the storm since the boats came home";
const PAGE_B: &str = "a letter waited on the table by the window for him\n\
    his sister had written it in a careful small hand before\n\
    the winter came and the road to the town was closed\n\
    he read it twice and then folded it into his coat";
const PAGE_C: &str = "across the bay the island showed one bright light\n\
    where the fishermen mended their nets in the evening\n\
    children ran between the houses calling to each other\n\
    and the smell of bread and salt drifted over the water";

#[test]
fn clean_scans_are_ordered() {
    for spreads in [false, true] {
        let (_, scan) = clean_book(spreads);
        let solved = solve(&scan.observations, &[]);
        let values = labels(&solved);
        assert_eq!(
            values,
            (1..=30).map(Some).collect::<Vec<_>>(),
            "spreads={spreads}"
        );
        assert!(
            solved
                .issues
                .iter()
                .all(|i| matches!(i, Issue::LowQuality { .. })),
            "{:?}",
            solved.issues
        );
    }
}

#[test]
fn place_after_moves_and_pins() {
    let (book, scan) = clean_book(false);
    let target = obs_of(&book, &scan, 5);
    let anchor = obs_of(&book, &scan, 10);
    let solved = solve(
        &scan.observations,
        &[ov(
            1,
            OverrideKind::PlaceAfter {
                target,
                anchor: Some(anchor),
            },
        )],
    );
    assert_eq!(position(&solved, target), position(&solved, anchor) + 1);
    assert_eq!(page(&solved, target).placement, Placement::Pinned);
    assert!(
        solved
            .issues
            .iter()
            .all(|i| !matches!(i, Issue::OverrideConflict { .. }))
    );

    let first = solve(
        &scan.observations,
        &[ov(
            1,
            OverrideKind::PlaceAfter {
                target,
                anchor: None,
            },
        )],
    );
    assert_eq!(position(&first, target), 0);
}

#[test]
fn conflicting_pins_report_and_later_wins() {
    let (book, scan) = clean_book(false);
    let a = obs_of(&book, &scan, 5);
    let b = obs_of(&book, &scan, 7);
    let anchor = obs_of(&book, &scan, 20);
    let solved = solve(
        &scan.observations,
        &[
            ov(
                1,
                OverrideKind::PlaceAfter {
                    target: a,
                    anchor: Some(anchor),
                },
            ),
            ov(
                2,
                OverrideKind::PlaceAfter {
                    target: b,
                    anchor: Some(anchor),
                },
            ),
        ],
    );
    assert_eq!(position(&solved, b), position(&solved, anchor) + 1);
    assert!(
        solved.issues.contains(&Issue::OverrideConflict {
            overrides: vec![1, 2]
        }),
        "{:?}",
        solved.issues
    );
    // Conflicts sort last.
    assert!(matches!(
        solved.issues.last(),
        Some(Issue::OverrideConflict { .. })
    ));
}

#[test]
fn set_label_wins_and_conflicts_are_reported() {
    let (book, scan) = clean_book(false);
    let target = obs_of(&book, &scan, 12);
    let solved = solve(
        &scan.observations,
        &[ov(
            3,
            OverrideKind::SetLabel {
                target,
                label: PageLabel::arabic(40),
            },
        )],
    );
    let slot = page(&solved, target);
    assert_eq!(slot.label, Some(PageLabel::arabic(40)));
    assert!(!slot.label_inferred);
    assert_eq!(slot.placement, Placement::Number);
    assert_eq!(solved.pages().last().unwrap().members, slot.members);
    // 12 is now missing; 31..=39 too.
    assert!(
        solved
            .slots
            .iter()
            .any(|s| matches!(s, Slot::Missing { label, .. } if *label == PageLabel::arabic(12)))
    );

    let conflicted = solve(
        &scan.observations,
        &[
            ov(
                3,
                OverrideKind::SetLabel {
                    target,
                    label: PageLabel::arabic(40),
                },
            ),
            ov(
                4,
                OverrideKind::SetLabel {
                    target,
                    label: PageLabel::arabic(12),
                },
            ),
        ],
    );
    assert_eq!(page(&conflicted, target).label, Some(PageLabel::arabic(12)));
    assert!(conflicted.issues.contains(&Issue::OverrideConflict {
        overrides: vec![3, 4]
    }));
}

#[test]
fn set_label_on_unnumbered_page() {
    let (book, scan) = clean_book(false);
    // Page 1 is a chapter opener without a printed number.
    let opener = obs_of(&book, &scan, 1);
    assert!(scan.observations[0].printed_number.is_none());
    let solved = solve(
        &scan.observations,
        &[ov(
            1,
            OverrideKind::SetLabel {
                target: opener,
                label: PageLabel::arabic(1),
            },
        )],
    );
    let slot = page(&solved, opener);
    assert_eq!(slot.label, Some(PageLabel::arabic(1)));
    assert!(!slot.label_inferred);
}

#[test]
fn exclude_removes_the_page() {
    let (book, scan) = clean_book(false);
    let target = obs_of(&book, &scan, 9);
    let solved = solve(
        &scan.observations,
        &[ov(1, OverrideKind::Exclude { target })],
    );
    assert!(solved.page_of(target).is_none());
    assert_eq!(solved.pages().count(), 29);
    assert!(
        solved
            .issues
            .iter()
            .any(|i| matches!(i, Issue::Missing { label, .. } if *label == PageLabel::arabic(9))),
        "{:?}",
        solved.issues
    );
}

#[test]
fn detach_and_merge() {
    let a = manual(1, SpreadSide::Single, 1, Some(3), PAGE_A);
    let a2 = manual(2, SpreadSide::Single, 2, Some(3), PAGE_A);
    let b = manual(3, SpreadSide::Single, 3, Some(4), PAGE_B);
    let observations = vec![a, a2, b];
    assert_eq!(solve(&observations, &[]).pages().count(), 2);

    let detached = solve(&observations, &[ov(1, OverrideKind::Detach { target: 2 })]);
    assert_eq!(detached.pages().count(), 3);
    assert!(
        detached.issues.contains(&Issue::DuplicateLabel {
            label: PageLabel::arabic(3),
            keys: vec![1, 2],
        }),
        "{:?}",
        detached.issues
    );

    let merged = solve(
        &observations,
        &[ov(
            1,
            OverrideKind::Merge {
                target: 1,
                other: 3,
            },
        )],
    );
    assert_eq!(merged.pages().count(), 1);
    assert_eq!(merged.pages().next().unwrap().members, vec![1, 2, 3]);

    // Detach then Merge of the same observation: the later Merge wins.
    let both = solve(
        &observations,
        &[
            ov(1, OverrideKind::Detach { target: 2 }),
            ov(
                2,
                OverrideKind::Merge {
                    target: 2,
                    other: 1,
                },
            ),
        ],
    );
    assert_eq!(both.pages().count(), 2);
    assert!(both.issues.contains(&Issue::OverrideConflict {
        overrides: vec![1, 2]
    }));
}

#[test]
fn same_still_is_never_merged() {
    // Identical text on both sides of one still (e.g. a mirrored glitch).
    let left = manual(1, SpreadSide::Left, 1, Some(2), PAGE_A);
    let right = manual(2, SpreadSide::Right, 1, Some(3), PAGE_A);
    assert!(same_page_score(&left, &right).abs() < f32::EPSILON);
    assert_eq!(solve(&[left, right], &[]).pages().count(), 2);
}

#[test]
fn prefer_shot_sets_best_and_base() {
    let mut good = manual(1, SpreadSide::Single, 1, Some(3), PAGE_A);
    good.quality_score = 0.95;
    let mut poor = manual(2, SpreadSide::Single, 2, Some(3), PAGE_A);
    poor.quality_score = 0.4;
    let observations = vec![good, poor];
    assert_eq!(solve(&observations, &[]).pages().next().unwrap().best, 1);
    let preferred = solve(
        &observations,
        &[ov(1, OverrideKind::PreferShot { target: 2 })],
    );
    let slot = preferred.pages().next().unwrap();
    assert_eq!(slot.best, 2);
    // Equal confidences: the base shot keeps its lines.
    assert!(slot.lines.iter().all(|l| l.source == 2));
}

#[test]
fn fusion_picks_the_better_line_end_to_end() {
    let truth: Vec<&str> = PAGE_A.lines().map(str::trim).collect();
    let mut a = manual(1, SpreadSide::Single, 1, Some(3), PAGE_A);
    a.body[1] = line(
        "and the kecper wa1ked slowly along the stonc wall toward",
        40.0,
    );
    let mut b = manual(2, SpreadSide::Single, 2, Some(3), PAGE_A);
    b.quality_score = 0.5;
    b.body[2] = line(
        "the lanp room whcre the old clock still kept its tine",
        35.0,
    );
    let solved = solve(&[a, b], &[]);
    let slot = solved.pages().next().unwrap();
    let text: Vec<&str> = slot.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(text, truth);
    assert_eq!((slot.lines[1].source, slot.lines[1].source_line), (2, 1));
    assert_eq!(slot.lines[2].source, 1);
}

#[test]
fn acknowledge_missing_suppresses_the_issue() {
    let (book, scan) = clean_book(false);
    let gone = obs_of(&book, &scan, 15);
    let observations: Vec<Observation> = scan
        .observations
        .iter()
        .filter(|o| o.id != gone)
        .cloned()
        .collect();
    let solved = solve(&observations, &[]);
    assert!(
        solved
            .issues
            .iter()
            .any(|i| matches!(i, Issue::Missing { label, .. } if label.value == 15))
    );
    let acknowledged = solve(
        &observations,
        &[ov(
            1,
            OverrideKind::AcknowledgeMissing {
                label: PageLabel::arabic(15),
            },
        )],
    );
    assert!(
        acknowledged
            .issues
            .iter()
            .all(|i| !matches!(i, Issue::Missing { .. }))
    );
    assert!(acknowledged.slots.iter().any(|s| matches!(
        s,
        Slot::Missing { label, acknowledged: true, .. } if label.value == 15
    )));
}

#[test]
fn spread_parity_corrects_a_misread() {
    let (book, mut scan) = clean_book(true);
    // Left page 12 misread as 17 (2 -> 7).
    let target = obs_of(&book, &scan, 12);
    let obs = scan
        .observations
        .iter_mut()
        .find(|o| o.id == target)
        .unwrap();
    obs.printed_number = Some(number(17, 0.8));
    let solved = solve(&scan.observations, &[]);
    let slot = page(&solved, target);
    assert_eq!(slot.label, Some(PageLabel::arabic(12)));
    assert!(slot.label_inferred);
    assert_eq!(slot.placement, Placement::CorrectedNumber);
    assert_eq!(labels(&solved), (1..=30).map(Some).collect::<Vec<_>>());
}

#[test]
fn capture_neighbors_correct_a_misread() {
    // Single pages: 158 misread as 188 between captures of 157 and 159.
    let texts = [PAGE_A, PAGE_B, PAGE_C];
    let mut observations: Vec<Observation> = (0..3)
        .map(|i| {
            manual(
                i + 1,
                SpreadSide::Single,
                i + 1,
                Some(157 + u32::try_from(i).unwrap()),
                texts[usize::try_from(i).unwrap()],
            )
        })
        .collect();
    observations[1].printed_number = Some(number(188, 0.7));
    let solved = solve(&observations, &[]);
    assert_eq!(labels(&solved), vec![Some(157), Some(158), Some(159)]);
}

#[test]
fn spread_partner_labels_an_unnumbered_page() {
    let (book, mut scan) = clean_book(true);
    let target = obs_of(&book, &scan, 16);
    scan.observations
        .iter_mut()
        .find(|o| o.id == target)
        .unwrap()
        .printed_number = None;
    let solved = solve(&scan.observations, &[]);
    let slot = page(&solved, target);
    assert_eq!(slot.label, Some(PageLabel::arabic(16)));
    assert!(slot.label_inferred);
}

#[test]
fn no_anchors_falls_back_to_capture_order() {
    let (_, mut scan) = clean_book(false);
    for obs in &mut scan.observations {
        obs.printed_number = None;
    }
    let solved = solve(&scan.observations, &[]);
    let order: Vec<_> = solved.pages().map(|p| p.key).collect();
    let mut expected: Vec<_> = scan.observations.iter().map(|o| o.id).collect();
    expected.sort_unstable();
    assert_eq!(order, expected);
    assert!(
        solved
            .pages()
            .all(|p| matches!(p.placement, Placement::CaptureOrder | Placement::Continuity))
    );
    assert!(solved.slots.iter().all(|s| matches!(s, Slot::Page(_))));
}

#[test]
fn no_anchors_uses_continuity_for_hyphen_joins() {
    // Captured B-part before A-part; A ends with a hyphen that B completes.
    let first = manual(
        1,
        SpreadSide::Single,
        1,
        None,
        "the gulls circled over the water\nand it was a remark-",
    );
    let second = manual(
        2,
        SpreadSide::Single,
        2,
        None,
        "He closed the door.\nThe night was long and cold.",
    );
    let third = manual(
        3,
        SpreadSide::Single,
        3,
        None,
        "able morning for the boats\nthat sailed out past the island.",
    );
    let solved = solve(&[first, second, third], &[]);
    let order: Vec<_> = solved.pages().map(|p| p.key).collect();
    assert_eq!(order, vec![1, 3, 2]);
    assert_eq!(solved.page_of(3).unwrap().placement, Placement::Continuity);
}

#[test]
fn missing_pages_are_classified() {
    // 3 ends mid-sentence, 5 starts lowercase completing a hyphen split: a
    // direct join, so the missing 4 is likely blank. 6 ends a sentence and 8
    // starts lowercase: text is missing.
    let p3 = manual(
        1,
        SpreadSide::Single,
        1,
        Some(3),
        "the lamp burned all night and the keeper\nsat by the remark-",
    );
    let p5 = manual(
        2,
        SpreadSide::Single,
        2,
        Some(5),
        "able window watching the sea roll in\nfrom the dark water. It was late.",
    );
    let p6 = manual(
        3,
        SpreadSide::Single,
        3,
        Some(6),
        "the storm came at last over the hills\nand nobody slept that night.",
    );
    let p8 = manual(
        4,
        SpreadSide::Single,
        4,
        Some(8),
        "with the boats tied up along the wall\nand the rope pulled tight in the wind",
    );
    let solved = solve(&[p3, p5, p6, p8], &[]);
    let missing: Vec<(u32, MissingKind)> = solved
        .slots
        .iter()
        .filter_map(|s| match s {
            Slot::Missing { label, kind, .. } => Some((label.value, *kind)),
            Slot::Page(_) => None,
        })
        .collect();
    assert_eq!(
        missing,
        vec![(4, MissingKind::LikelyBlank), (7, MissingKind::LikelyText)]
    );
    // LikelyText ranks first, other missing pages after.
    assert_eq!(
        solved.issues[0],
        Issue::Missing {
            label: PageLabel::arabic(7),
            kind: MissingKind::LikelyText,
        }
    );
}

#[test]
fn issues_are_prioritized() {
    let (book, mut scan) = clean_book(false);
    let poor = obs_of(&book, &scan, 3);
    let fair = obs_of(&book, &scan, 4);
    for obs in &mut scan.observations {
        if obs.id == poor {
            obs.grade = QualityGrade::Poor;
        } else if obs.id == fair {
            obs.grade = QualityGrade::Acceptable;
        }
    }
    let gone = obs_of(&book, &scan, 20);
    scan.observations.retain(|o| o.id != gone);
    let solved = solve(&scan.observations, &[]);
    let kinds: Vec<u8> = solved
        .issues
        .iter()
        .map(|i| match i {
            Issue::Missing {
                kind: MissingKind::LikelyText,
                ..
            } => 0,
            Issue::LowQuality {
                grade: QualityGrade::Poor,
                ..
            } => 1,
            Issue::DuplicateLabel { .. } => 2,
            Issue::UncertainOrder { .. } => 3,
            Issue::Missing { .. } => 4,
            Issue::LowQuality { .. } => 5,
            Issue::OverrideConflict { .. } => 6,
        })
        .collect();
    assert!(
        kinds.windows(2).all(|w| w[0] <= w[1]),
        "{:?}",
        solved.issues
    );
    assert!(solved.issues.contains(&Issue::LowQuality {
        key: poor,
        grade: QualityGrade::Poor
    }));
    assert!(solved.issues.contains(&Issue::LowQuality {
        key: fair,
        grade: QualityGrade::Acceptable
    }));
}

#[test]
fn same_page_score_separates_pages() {
    let (book, scan) = simulate_noisy();
    let a = &scan.observations;
    let mut same = Vec::new();
    let mut different = Vec::new();
    for (i, x) in a.iter().enumerate() {
        for y in &a[i + 1..] {
            if x.still_id == y.still_id {
                continue;
            }
            let score = same_page_score(x, y);
            if scan.truth[&x.id] == scan.truth[&y.id] {
                same.push(score);
            } else {
                different.push(score);
            }
        }
    }
    let _ = book;
    // Margin: different pages share almost no shingles.
    let mut max_containment = 0.0_f32;
    for (i, x) in a.iter().enumerate() {
        for y in &a[i + 1..] {
            if scan.truth[&x.id] != scan.truth[&y.id] {
                let (fx, fy) = (Fingerprint::new(x), Fingerprint::new(y));
                let common = fx
                    .shingles3
                    .iter()
                    .filter(|s| fy.shingles3.binary_search(s).is_ok())
                    .count();
                let smaller = fx.shingles3.len().min(fy.shingles3.len()).max(1);
                #[allow(clippy::cast_precision_loss)]
                let containment = common as f32 / smaller as f32;
                max_containment = max_containment.max(containment);
                assert!(bocr_ordering::evidence(&fx, &fy).is_none());
            }
        }
    }
    assert!(max_containment < 0.1, "{max_containment}");
    assert!(!same.is_empty());
    assert!(same.iter().all(|s| *s >= 0.5), "{same:?}");
    assert!(different.iter().all(|s| *s < 0.3));
}

fn simulate_noisy() -> (Book, Scan) {
    let book = generate_book(&BookSpec::default(), 3);
    let scan = simulate_scan(
        &book,
        &ScanSpec {
            repeat: 0.6,
            ..ScanSpec::default()
        },
        9,
    );
    (book, scan)
}

#[test]
fn continuity_cases() {
    assert!(continuity("he walked to the remark-", "able harbor") > 0.9);
    assert!(continuity("and so she said that the", "harbor was empty") > 0.85);
    assert!(continuity("It was over.", "and then") < 0.2);
    assert!(continuity("It was over.", "The next day") > 0.4);
    assert!(continuity("It was over.", "The next day") < 0.7);
    assert!((continuity("", "") - 0.5).abs() < f32::EPSILON);
}

#[test]
fn empty_input() {
    let solved = solve(&[], &[]);
    assert!(solved.slots.is_empty() && solved.issues.is_empty());
}

/// Prose from a tiny phrase vocabulary (as in the mobile-core end-to-end
/// test): different pages share many word 3-shingles and some 5-shingles.
fn phrase_prose(seed: u64, sentences: usize) -> String {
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

/// A page of phrase prose wrapped at ~60 characters.
fn phrase_page(number: u32) -> String {
    let text = (0..3)
        .map(|p| phrase_prose(u64::from(number) * 3 + p, 6))
        .collect::<Vec<_>>()
        .join(" ");
    let mut lines = vec![String::new()];
    for word in text.split_whitespace() {
        let last = lines.last_mut().unwrap();
        if !last.is_empty() && last.len() + word.len() + 1 > 60 {
            lines.push(word.to_owned());
        } else {
            if !last.is_empty() {
                last.push(' ');
            }
            last.push_str(word);
        }
    }
    lines.join("\n")
}

#[test]
fn shared_phrases_do_not_merge_pages() {
    // Labeled: every pair of distinct pages stays apart; repeated shots merge.
    let mut observations = Vec::new();
    let mut id = 1;
    for number in 1..=8_u32 {
        for _ in 0..2 {
            observations.push(manual(
                id,
                SpreadSide::Single,
                id,
                Some(number),
                &phrase_page(number),
            ));
            id += 1;
        }
    }
    let solved = solve(&observations, &[]);
    assert_eq!(labels(&solved), (1..=8).map(Some).collect::<Vec<_>>());
    assert!(solved.pages().all(|p| p.members.len() == 2));
    for a in &observations {
        for b in &observations {
            let same = a.printed_number.as_ref().unwrap().label
                == b.printed_number.as_ref().unwrap().label;
            if a.id != b.id && !same {
                assert!(same_page_score(a, b) < 0.5, "{} vs {}", a.id, b.id);
            }
        }
    }

    let max_j5 = observations
        .iter()
        .flat_map(|a| observations.iter().map(move |b| (a, b)))
        .filter(|(a, b)| {
            a.printed_number.as_ref().unwrap().label != b.printed_number.as_ref().unwrap().label
        })
        .map(|(a, b)| Fingerprint::new(a).jaccard5(&Fingerprint::new(b)))
        .fold(0.0_f32, f32::max);
    println!("phrase prose: max 5-shingle Jaccard between distinct pages {max_j5:.3}");
    let max_run = observations
        .iter()
        .flat_map(|a| observations.iter().map(move |b| (a, b)))
        .filter(|(a, b)| {
            a.printed_number.as_ref().unwrap().label != b.printed_number.as_ref().unwrap().label
        })
        .map(|(a, b)| Fingerprint::new(a).ordered_overlap(&Fingerprint::new(b)))
        .fold((0, 0), |acc, o| (acc.0.max(o.words), acc.1.max(o.lines)));
    println!(
        "phrase prose: max ordered overlap between distinct pages {} words, {} lines",
        max_run.0, max_run.1
    );
    assert!(max_j5 < bocr_ordering::LABEL_VETO_OVERRIDE_J5 / 2.0);

    // Unlabeled, different stills: distinct pages never merge.
    let unlabeled: Vec<Observation> = (1..=8_i64)
        .map(|i| {
            manual(
                100 + i,
                SpreadSide::Single,
                100 + i,
                None,
                &phrase_page(u32::try_from(i).unwrap()),
            )
        })
        .collect();
    let clusters = bocr_ordering::cluster(&unlabeled, &[]);
    assert_eq!(clusters.len(), 8, "{clusters:?}");
    for (i, a) in unlabeled.iter().enumerate() {
        for b in &unlabeled[i + 1..] {
            assert!(same_page_score(a, b) < 0.5, "{} vs {}", a.id, b.id);
        }
    }
}

#[test]
fn confident_different_labels_veto_merges() {
    // Identical text but confidently read, unrelated numbers: two pages.
    let a = manual(1, SpreadSide::Single, 1, Some(12), PAGE_A);
    let b = manual(2, SpreadSide::Single, 2, Some(40), PAGE_A);
    assert_eq!(solve(&[a.clone(), b.clone()], &[]).pages().count(), 2);
    // A digit confusion (12 <-> 17) with overwhelming text: the same page.
    let c = manual(3, SpreadSide::Single, 3, Some(17), PAGE_A);
    assert_eq!(solve(&[a.clone(), c], &[]).pages().count(), 1);
    // Several shots read 12 and one, with the same text, reads 40 (a
    // footnote digit or a margin-pass misread): outvoted, it joins them.
    let shots: Vec<Observation> = (4..=6)
        .map(|id| manual(id, SpreadSide::Single, id, Some(12), PAGE_A))
        .chain(std::iter::once(b.clone()))
        .collect();
    let solved = solve(&shots, &[]);
    assert_eq!(solved.pages().count(), 1);
    assert_eq!(
        solved.pages().next().and_then(|page| page.label),
        Some(PageLabel::arabic(12))
    );
    // Merge overrides still win.
    let merged = solve(
        &[a, b],
        &[ov(
            1,
            OverrideKind::Merge {
                target: 1,
                other: 2,
            },
        )],
    );
    assert_eq!(merged.pages().count(), 1);
}

/// Order-aware overlap of distinct pages of very repetitive prose (shared
/// sentences, phrases and line openings) stays below every identity
/// threshold, with margin.
#[test]
fn repeated_phrases_are_no_ordered_overlap() {
    assert_repeated_phrases_apart(90.0);
}

/// As above with every line read unreliably (low line confidence: a
/// blurred or shaded shot, whose lines may match with half their words
/// misread) but the differing words read confidently.
#[test]
fn repeated_phrases_read_unreliably_are_no_ordered_overlap() {
    assert_repeated_phrases_apart(50.0);
}

fn assert_repeated_phrases_apart(confidence: f32) {
    let prints: Vec<Fingerprint> = (1..=60_u32)
        .map(|n| {
            let mut observation = manual(
                i64::from(n),
                SpreadSide::Single,
                i64::from(n),
                None,
                &phrase_page(n),
            );
            for line in &mut observation.body {
                line.confidence = confidence;
            }
            Fingerprint::new(&observation)
        })
        .collect();
    let mut max = (0, 0, 0);
    for (i, a) in prints.iter().enumerate() {
        for b in &prints[i + 1..] {
            let overlap = a.ordered_overlap(b);
            assert!(!overlap.is_strong(), "{} vs {}: {overlap:?}", a.id, b.id);
            max = (
                max.0.max(overlap.words),
                max.1.max(overlap.edge_words),
                max.2.max(overlap.line_words),
            );
        }
    }
    println!(
        "phrase prose, 60 pages: max passage {} words, edge passage {} words, line chain {} words",
        max.0, max.1, max.2
    );
    assert!(max.0 * 4 <= bocr_ordering::RUN_MIN_WORDS * 3, "{max:?}");
    assert!(
        max.2 * 4 <= bocr_ordering::RUN_MIN_LINE_WORDS * 3,
        "{max:?}"
    );
}

/// Shots read by an older pipeline still group with their page and vote
/// for its label, but when the page has shots of the newest version
/// present, only those give its text.
#[test]
fn old_pipeline_shots_give_no_text_beside_newer_ones() {
    let mut old = manual(1, SpreadSide::Single, 1, Some(12), PAGE_A);
    // The old pipeline mixed a neighbour page's text into the lines.
    for line in &mut old.body {
        line.words.push(OcrWord {
            text: "neighbour".to_owned(),
            confidence: 95.0,
            bbox: BBox::default(),
        });
    }
    old.quality_score = 0.99;
    let mut new = manual(2, SpreadSide::Single, 2, Some(12), PAGE_A);
    new.pipeline_version = 1;
    new.quality_score = 0.5;
    let solved = solve(&[old.clone(), new], &[]);
    let pages: Vec<&PageSlot> = solved.pages().collect();
    assert_eq!(pages.len(), 1);
    assert_eq!(pages[0].members, [1, 2]);
    assert_eq!(
        pages[0].text(),
        PAGE_A.lines().map(str::trim).collect::<Vec<_>>().join("\n")
    );
    assert!(
        pages[0]
            .lines
            .iter()
            .all(|l| l.readings.iter().all(|r| r.observation == 2))
    );
    // Alone, the old shot still gives the page its text.
    let alone = solve(&[old], &[]);
    assert!(alone.pages().next().unwrap().text().contains("neighbour"));
}

/// A short page (a chapter opener) whose top and bottom were seen and whose
/// text is clean is complete, however few lines it has; without its ends
/// seen it is compared with the book's full pages.
#[test]
fn short_page_with_both_ends_seen_is_complete() {
    let full = |id: i64, value: u32| {
        let text: Vec<String> = (0..30)
            .map(|i| format!("the keeper walked along line {i} of page {value} toward the harbor"))
            .collect();
        manual(id, SpreadSide::Single, id, Some(value), &text.join("\n"))
    };
    let mut shots: Vec<Observation> = (1..=6)
        .map(|i| full(i, 10 + u32::try_from(i).unwrap()))
        .collect();
    let mut opener = manual(7, SpreadSide::Single, 7, Some(17), PAGE_A);
    opener.header_text = Some("CHAPTER TWO".to_owned());
    shots.push(opener.clone());
    let book = solve(&shots, &[]);
    let page = book.page_of(7).unwrap();
    assert!(page.top_seen && page.bottom_seen, "{page:?}");
    let complete = bocr_ordering::completeness(&book);
    assert!(
        (complete[&page.key].fraction - 1.0).abs() < f32::EPSILON,
        "{:?}",
        complete[&page.key]
    );
    let coverage = bocr_ordering::page_coverage(page, &shots, complete.get(&page.key));
    assert!(coverage.done, "{coverage:?}");
    // No running head and no page number: ends unknown, the estimate rules.
    opener.header_text = None;
    opener.printed_number = None;
    shots.pop();
    shots.push(opener);
    let book = solve(&shots, &[]);
    let page = book.page_of(7).unwrap();
    assert!(!page.top_seen && !page.bottom_seen);
    let complete = bocr_ordering::completeness(&book);
    assert!(
        complete[&page.key].fraction < 1.0,
        "{:?}",
        complete[&page.key]
    );
}

/// A mostly unreadable shot: `lines` lines of junk read at low confidence,
/// with a misread page number.
fn smeared(id: i64, lines: usize, number: Option<u32>) -> Observation {
    let text: Vec<String> = (0..lines)
        .map(|i| format!("tl1e rn{id}orn{i}ng carne{id} s1owly{i} ovcr tbe{id} watcr aud"))
        .collect();
    let mut shot = manual(id, SpreadSide::Single, id, None, &text.join("\n"));
    for line in &mut shot.body {
        line.confidence = 45.0;
    }
    shot.printed_number = number.map(|value| number_read(value, 0.8));
    shot
}

fn number_read(value: u32, confidence: f32) -> PrintedPageNumber {
    PrintedPageNumber {
        label: PageLabel::arabic(value),
        raw: value.to_string(),
        confidence,
        position: MarginPosition::Footer,
        horizontal: HorizontalPosition::Center,
    }
}

/// A mostly unreadable shot that joins no page makes no page: it is set
/// aside (not a slot, its misread number no label, no gap), unless the user
/// names it in an override. Short clean pages, blank captures and short
/// junk (an illustration) are never set aside.
#[test]
fn unreadable_shots_make_no_page() {
    let a = manual(1, SpreadSide::Single, 1, Some(12), PAGE_A);
    let b = manual(2, SpreadSide::Single, 2, Some(13), PAGE_B);
    let junk = smeared(3, 12, Some(40));
    assert!(bocr_ordering::is_unreadable(&junk));
    let book = solve(&[a.clone(), b.clone(), junk.clone()], &[]);
    assert_eq!(book.unplaced, [3]);
    assert_eq!(book.pages().count(), 2);
    assert!(
        book.slots
            .iter()
            .all(|slot| !matches!(slot, Slot::Missing { .. }))
    );
    // Named by the user: placed as usual.
    let labeled = solve(
        &[a.clone(), b.clone(), junk],
        &[ov(
            1,
            OverrideKind::SetLabel {
                target: 3,
                label: PageLabel::arabic(14),
            },
        )],
    );
    assert!(labeled.unplaced.is_empty());
    assert_eq!(labeled.pages().count(), 3);
    // Not unreadable: a short clean page, junk with a page number read with
    // certainty, a blank page whose number was read.
    let short = manual(
        4,
        SpreadSide::Single,
        4,
        None,
        "Chapter Two\nthe end of it all",
    );
    let mut numbered = smeared(7, 12, None);
    numbered.printed_number = Some(number_read(15, 0.95));
    let mut numbered_blank = manual(8, SpreadSide::Single, 8, None, "");
    numbered_blank.body.clear();
    numbered_blank.printed_number = Some(number_read(16, 0.95));
    for shot in [&short, &numbered, &numbered_blank] {
        assert!(!bocr_ordering::is_unreadable(shot), "{}", shot.id);
    }
    // Set aside: a capture with no text and no number (the table seen while
    // turning a page), a few junk lines with no number (nothing to place).
    let mut blank = manual(5, SpreadSide::Single, 5, None, "");
    blank.body.clear();
    let picture = smeared(6, 4, None);
    for shot in [&blank, &picture] {
        assert!(bocr_ordering::is_unreadable(shot), "{}", shot.id);
    }
    let book = solve(
        &[a, b, short, blank, picture, numbered, numbered_blank],
        &[],
    );
    assert_eq!(book.unplaced, [5, 6]);
    assert_eq!(book.pages().count(), 5);
}

/// A mostly unreadable hand shot whose readable lines match a page's lines
/// in order joins that page, whatever page number it misread, and gives it
/// no text.
#[test]
fn unreadable_shot_with_matching_lines_joins_its_page() {
    let text: Vec<String> = (0..24)
        .map(|i| format!("the keeper walked along the harbor wall on line {i} of the long page"))
        .collect();
    let page = manual(1, SpreadSide::Single, 1, Some(8), &text.join("\n"));
    let mut shot = manual(2, SpreadSide::Single, 2, None, &text.join("\n"));
    // Half the lines smeared to junk, the rest read with misread tails.
    for (index, line) in shot.body.iter_mut().enumerate() {
        line.confidence = 50.0;
        if index % 2 == 1 {
            for word in &mut line.words {
                word.text = "tl1e".to_owned();
                word.confidence = 30.0;
            }
        }
    }
    shot.printed_number = Some(number_read(4, 0.8));
    assert!(bocr_ordering::is_unreadable(&shot));
    let book = solve(&[page, shot], &[]);
    assert!(book.unplaced.is_empty());
    let slot = book.page_of(1).unwrap();
    assert_eq!(slot.members, [1, 2]);
    assert_eq!(slot.label, Some(PageLabel::arabic(8)));
    assert_eq!(slot.text(), text.join("\n"));
}

/// A view caught mid page-turn: pieces of two pages, read Poor, no number.
/// Its text is all on those pages, so it is set aside rather than becoming a
/// third page; read Good, the same shot is kept (it may be all a page has).
#[test]
fn a_poor_shot_of_two_pages_pieces_is_set_aside() {
    let a = manual(1, SpreadSide::Single, 1, Some(5), PAGE_A);
    let b = manual(2, SpreadSide::Single, 2, Some(6), PAGE_B);
    let pieces = "xq the keeper walked slowly along\n\
        zz the lamp room where the old\n\
        his sister had written it in\n\
        he read it twice and then";
    let mut turn = manual(3, SpreadSide::Single, 3, None, pieces);
    turn.grade = QualityGrade::Poor;
    let book = solve(&[a.clone(), b.clone(), turn.clone()], &[]);
    assert_eq!(book.unplaced, [3]);
    assert_eq!(book.pages().count(), 2);
    turn.grade = QualityGrade::Good;
    let book = solve(&[a, b, turn], &[]);
    assert!(!book.unplaced.contains(&3));
}
