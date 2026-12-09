//! Real-device sessions (`fixtures/recorded`, not committed: copyrighted
//! book pages). Skipped when the fixtures are absent.

use std::path::{Path, PathBuf};

use bocr_ocr_models::{
    HorizontalPosition, MarginPosition, OcrLine, PageLabel, PageReading, PrintedPageNumber,
};
use bocr_ordering::{completeness, fuse, page_coverage, solve};
use bocr_ordering_models::{Observation, SpreadSide};

/// The recorded book directory, if present.
fn book_dir() -> Option<PathBuf> {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/recorded/marriage-family-life");
    dir.join("session-1").is_dir().then_some(dir)
}

/// Readings of the current pipeline (the lead's replay of the session,
/// copied to `replayed/session-1`), else the recorded ones.
fn session_dir(dir: &Path) -> &'static str {
    if dir.join("replayed/session-1").is_dir() {
        "replayed/session-1"
    } else {
        "session-1"
    }
}

/// Observation of shot `trigger` the way the app builds it
/// (`bocr_mobile_core::overview::to_observation`).
fn observation(dir: &Path, trigger: u32) -> Option<Observation> {
    observation_in(dir, session_dir(dir), trigger)
}

/// [`observation`] from the readings in `dir`/`sessions`.
fn observation_in(dir: &Path, sessions: &str, trigger: u32) -> Option<Observation> {
    let path = dir.join(format!("{sessions}/reading-{trigger}-single.json"));
    let text = std::fs::read_to_string(path).ok()?;
    let mut recorded: serde_json::Value = serde_json::from_str(&text).expect("reading json");
    let id = recorded["observation_id"].as_i64().expect("observation id");
    let side = recorded["side"].as_str().unwrap_or_default().to_owned();
    let reading: PageReading =
        serde_json::from_value(recorded["reading"].take()).expect("page reading");
    Some(Observation {
        id,
        seq: u64::try_from(id).unwrap_or(0),
        session_id: 1,
        still_id: id,
        side: match side.as_str() {
            "Left" => SpreadSide::Left,
            "Right" => SpreadSide::Right,
            _ => SpreadSide::Single,
        },
        printed_number: reading.printed_number.clone(),
        header_text: reading.header_text.clone(),
        body: reading.body().cloned().collect::<Vec<OcrLine>>(),
        quality_score: reading.quality.score,
        grade: reading.quality.grade,
        occluded: reading.occluded.clone(),
        page_size: (reading.ocr.width, reading.ocr.height),
        pipeline_version: 0,
    })
}

/// Every recorded shot of session 1, in trigger order.
///
/// The app also takes the fast margin pass's page number when the full
/// reading has none; in the replay that pass misread shot 11 (page 6) as
/// "4", which is set here (the readings do not store it).
fn session(dir: &Path) -> Vec<Observation> {
    session_in(dir, session_dir(dir))
}

/// [`session`] from the readings in `dir`/`sessions`.
fn session_in(dir: &Path, sessions: &str) -> Vec<Observation> {
    let quick = quick_labels(&dir.join(sessions).join("events.jsonl"));
    let mut shots = Vec::new();
    for trigger in 1..=40 {
        let Some(mut shot) = observation_in(dir, sessions, trigger) else {
            continue;
        };
        if shot.printed_number.is_none()
            && let Some(value) = quick.get(&trigger)
        {
            shot.printed_number = Some(PrintedPageNumber {
                label: PageLabel::arabic(*value),
                raw: value.to_string(),
                confidence: QUICK_CONFIDENCE,
                position: MarginPosition::Footer,
                horizontal: HorizontalPosition::Center,
            });
        }
        shots.push(shot);
    }
    // Older replays kept no events: shot 11's known margin-pass misread.
    if quick.is_empty()
        && sessions.starts_with("replayed/")
        && let Some(shot) = shots.iter_mut().find(|o| o.id == 11)
        && shot.printed_number.is_none()
    {
        shot.printed_number = Some(PrintedPageNumber {
            label: PageLabel::arabic(4),
            raw: "4".to_owned(),
            confidence: QUICK_CONFIDENCE,
            position: MarginPosition::Footer,
            horizontal: HorizontalPosition::Left,
        });
    }
    shots
}

/// Confidence given to a fast margin pass's page number (the events do not
/// record it).
const QUICK_CONFIDENCE: f32 = 0.8;

/// Page numbers the fast margin pass read per trigger (`QuickRead` events),
/// which the app uses when the full reading has none.
fn quick_labels(events: &Path) -> std::collections::BTreeMap<u32, u32> {
    let mut out = std::collections::BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(events) else {
        return out;
    };
    for line in text.lines() {
        let Some(rest) = line.split("QuickRead { trigger_id: ").nth(1) else {
            continue;
        };
        let trigger = rest
            .split(',')
            .next()
            .and_then(|t| t.trim().parse::<u32>().ok());
        let value = rest
            .split("label: Some(\\\"")
            .nth(1)
            .and_then(|v| v.split('\\').next())
            .and_then(|v| v.parse::<u32>().ok());
        if let (Some(trigger), Some(value)) = (trigger, value) {
            out.insert(trigger, value);
        }
    }
    out
}

/// Word tokens for WER, normalized as `truth/README.txt` says: lowercase,
/// curly quotes and dashes made ASCII, punctuation stripped at word edges,
/// single-digit tokens (footnote markers) dropped.
fn tokens(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| {
            word.chars()
                .map(|c| match c {
                    '\u{2018}' | '\u{2019}' => '\'',
                    '\u{201c}' | '\u{201d}' => '"',
                    '\u{2013}' | '\u{2014}' => '-',
                    c => c,
                })
                .collect::<String>()
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|word| {
            !word.is_empty() && !(word.len() == 1 && word.chars().all(|c| c.is_ascii_digit()))
        })
        .collect()
}

/// Word error rate of `hypothesis` against `truth`.
#[allow(clippy::cast_precision_loss)] // Word counts.
fn wer(truth: &str, hypothesis: &str) -> f64 {
    let (t, h) = (tokens(truth), tokens(hypothesis));
    let mut previous: Vec<usize> = (0..=h.len()).collect();
    for (i, a) in t.iter().enumerate() {
        let mut row = vec![i + 1; h.len() + 1];
        for (j, b) in h.iter().enumerate() {
            row[j + 1] = (previous[j] + usize::from(a != b))
                .min(previous[j + 1] + 1)
                .min(row[j] + 1);
        }
        previous = row;
    }
    previous[h.len()] as f64 / t.len().max(1) as f64
}

/// The page's truth text, if typed.
fn truth(dir: &Path, page: u32) -> Option<String> {
    std::fs::read_to_string(dir.join(format!("truth/page-{page}.txt"))).ok()
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn page_5_fuses_to_the_clean_majority() {
    let Some(dir) = book_dir() else { return };
    let shots: Vec<Observation> = (1..=8).filter_map(|t| observation(&dir, t)).collect();
    assert_eq!(shots.len(), 8);
    let refs: Vec<&Observation> = shots.iter().collect();
    let best = shots
        .iter()
        .max_by(|a, b| {
            a.quality_score
                .total_cmp(&b.quality_score)
                .then(b.id.cmp(&a.id))
        })
        .map(|o| o.id)
        .unwrap();
    let fused = fuse(&refs, best);
    let text: Vec<&str> = fused.iter().map(|line| line.text.as_str()).collect();
    for line in &fused {
        println!(
            "{:>3} {:>2}:{:<3} {}{}",
            line.confidence.round(),
            line.source,
            line.source_line,
            if line.suspect { "? " } else { "  " },
            line.text
        );
    }
    let joined = text.join("\n");
    assert!(
        text.iter()
            .any(|l| l.starts_with("opportunities for the Christian Church. The Emperor")),
        "{joined}"
    );
    assert!(
        text.iter()
            .any(|l| l.starts_with("practical problems arising for Christian life")),
        "{joined}"
    );
    assert!(!joined.contains("fhe J nities"), "{joined}");
    assert!(!joined.contains("ll wheal"), "{joined}");
    // The running footer one shot (of eight) took for body text.
    assert!(!joined.contains("MARRIAGE AND FAMILY"), "{joined}");
    if let Some(truth) = truth(&dir, 5) {
        let fused_wer = wer(&truth, &joined);
        let shot_wers: Vec<(i64, f64)> = shots
            .iter()
            .map(|shot| (shot.id, wer(&truth, &shot.body_text())))
            .collect();
        println!("fused WER {fused_wer:.4}; shots {shot_wers:?}");
        let best_shot = shot_wers.iter().map(|(_, w)| *w).fold(f64::MAX, f64::min);
        assert!(fused_wer <= best_shot + 0.005, "{fused_wer} vs {best_shot}");
    }
}

#[test]
#[ignore = "needs local recorded fixtures"]
fn session_1_solves_and_reports_coverage() {
    let Some(dir) = book_dir() else { return };
    let shots = session(&dir);
    let book = solve(&shots, &[]);
    let complete = completeness(&book);
    for page in book.pages() {
        let coverage = page_coverage(page, &shots, complete.get(&page.key));
        println!("  completeness {:?}", complete.get(&page.key));
        println!(
            "page {:?} key {} members {:?} lines {} suspect {} done {} reference {} missing {:?} where {:?}",
            page.label,
            page.key,
            page.members,
            page.lines.len(),
            page.suspect_lines,
            coverage.done,
            coverage.reference,
            coverage.missing,
            coverage.where_missing,
        );
        for (index, line) in page.lines.iter().enumerate() {
            if !line.is_clean() {
                println!(
                    "    {index} suspect {} cut {}/{} {:?}: {}",
                    line.suspect,
                    line.cut_start,
                    line.cut_end,
                    line.readings
                        .iter()
                        .map(|r| (r.observation, r.line))
                        .collect::<Vec<_>>(),
                    line.text
                );
            }
        }
    }
    let members = |shot: i64| book.page_of(shot).map(|page| page.members.clone());
    if session_dir(&dir) == "replayed/session-1" {
        // A blurry, curled shot reading a footnote digit as its number (5),
        // a hand shot whose margin pass misread "4" (11) and a heavily
        // occluded, badly read hand shot (10) join their pages; pages 8 and
        // 9, sharing phrases, stay apart.
        assert_eq!(members(1), Some(vec![1, 2, 3, 4, 5, 6, 7, 8]));
        assert_eq!(members(11), Some(vec![10, 11, 12, 13]));
        assert_eq!(members(14), Some(vec![14, 15]));
        assert_eq!(members(16), Some(vec![16, 17]));
        assert_eq!(members(18), Some(vec![18, 19]));
        // Clean pages are done; their suspect-looking lines (names, a
        // footnote digit) are confirmed by several shots.
        for shot in [1, 14] {
            let page = book.page_of(shot).unwrap();
            let coverage = page_coverage(page, &shots, complete.get(&page.key));
            assert!(coverage.done, "page of {shot}: {coverage:?}");
        }
    } else {
        assert_eq!(members(1).map(|m| m[..4].to_vec()), Some(vec![1, 2, 3, 4]));
    }
    assert_eq!(
        book.page_of(1)
            .map(|page| page_coverage(page, &shots, None).reference),
        book.page_of(1)
            .and_then(|page| page.members.iter().max().copied())
    );
    for (page, shot) in [(5, 1), (7, 14)] {
        if let Some(truth) = truth(&dir, page)
            && let Some(slot) = book.page_of(shot)
        {
            println!("page {page} WER {:.4}", wer(&truth, &slot.text()));
        }
    }
}

/// Page 6 was shot four times with a hand in different places (shots
/// 10-13); OCR read several printed lines as two parts on either side of the
/// hand. The page fuses to its printed lines, each once, close to the truth.
#[test]
#[ignore = "needs local recorded fixtures"]
fn page_6_hand_shots_fuse_line_for_line() {
    let Some(dir) = book_dir() else { return };
    if session_dir(&dir) != "replayed/session-1" {
        return;
    }
    let shots = session(&dir);
    let book = solve(&shots, &[]);
    let page = book.page_of(12).expect("page 6");
    assert_eq!(page.members, vec![10, 11, 12, 13]);
    for line in &page.lines {
        println!(
            "{}{} {}",
            if line.suspect { "?" } else { " " },
            if line.cut_start || line.cut_end {
                "cut"
            } else {
                "   "
            },
            line.text
        );
    }
    let Some(truth) = truth(&dir, 6) else { return };
    let printed = truth.lines().filter(|line| !line.trim().is_empty()).count();
    assert!(
        page.lines.len().abs_diff(printed) <= 1,
        "{} fused lines for {printed} printed",
        page.lines.len()
    );
    // Each printed line once: no fused line is a part of another.
    assert!(
        page.lines
            .iter()
            .all(|line| !line.cut_start && !line.cut_end)
    );
    let fused_wer = wer(&truth, &page.text());
    println!("page 6 WER {fused_wer:.4}");
    assert!(fused_wer <= 0.03, "{fused_wer}");
}

/// Shot 10 of page 6 is heavily occluded and partly garbled, and reads
/// differently whenever the hand mask changes: it joins page 6 under every
/// replay kept (`replayed/session-1`, the current pipeline, and
/// `replayed/session-1-prev`, an earlier one with other occluder boxes).
#[test]
#[ignore = "needs local recorded fixtures"]
fn occluded_shot_joins_its_page_across_replays() {
    let Some(dir) = book_dir() else { return };
    for sessions in ["replayed/session-1", "replayed/session-1-prev"] {
        if !dir.join(sessions).is_dir() {
            continue;
        }
        let shots = session_in(&dir, sessions);
        let book = solve(&shots, &[]);
        let members = |shot: i64| book.page_of(shot).map(|page| page.members.clone());
        assert_eq!(members(10), Some(vec![10, 11, 12, 13]), "{sessions}");
        assert_eq!(members(16), Some(vec![16, 17]), "{sessions}");
        assert_eq!(members(18), Some(vec![18, 19]), "{sessions}");
        assert_eq!(members(1), Some(vec![1, 2, 3, 4, 5, 6, 7, 8]), "{sessions}");
    }
}

/// Both scan sessions of the book as the app holds them: session 1 read by
/// the old pipeline (version 0, its recorded readings: neighbour text mixed
/// in) and session 3 by the current one (version 1). Stills are per
/// session and trigger (a spread's two sides share one).
fn both_sessions(dir: &Path) -> Vec<Observation> {
    sessions_book(dir, &[(1, "session-1", 0), (3, "session-3", 1)])
}

/// Observations of the given sessions `(session id, folder, pipeline
/// version)` as one book, with the fast margin pass's page numbers from each
/// session's events where the full reading has none (as the app does).
fn sessions_book(dir: &Path, sessions: &[(i64, &str, u32)]) -> Vec<Observation> {
    let mut shots = Vec::new();
    for &(session, sessions, version) in sessions {
        let quick = quick_labels(&dir.join(sessions).join("events.jsonl"));
        for trigger in 1..=40_i64 {
            for side in ["single", "left", "right"] {
                let path = dir.join(format!("{sessions}/reading-{trigger}-{side}.json"));
                let Ok(text) = std::fs::read_to_string(path) else {
                    continue;
                };
                let mut recorded: serde_json::Value =
                    serde_json::from_str(&text).expect("reading json");
                let id = recorded["observation_id"].as_i64().expect("observation id");
                let reading: PageReading =
                    serde_json::from_value(recorded["reading"].take()).expect("page reading");
                let printed_number = reading.printed_number.clone().or_else(|| {
                    let value = quick.get(&u32::try_from(trigger).ok()?)?;
                    Some(PrintedPageNumber {
                        label: PageLabel::arabic(*value),
                        raw: value.to_string(),
                        confidence: QUICK_CONFIDENCE,
                        position: MarginPosition::Footer,
                        horizontal: HorizontalPosition::Center,
                    })
                });
                shots.push(Observation {
                    id,
                    seq: u64::try_from(id).unwrap_or(0),
                    session_id: session,
                    still_id: session * 1000 + trigger,
                    side: match side {
                        "left" => SpreadSide::Left,
                        "right" => SpreadSide::Right,
                        _ => SpreadSide::Single,
                    },
                    printed_number,
                    header_text: reading.header_text.clone(),
                    body: reading.body().cloned().collect::<Vec<OcrLine>>(),
                    quality_score: reading.quality.score,
                    grade: reading.quality.grade,
                    occluded: reading.occluded.clone(),
                    page_size: (reading.ocr.width, reading.ocr.height),
                    pipeline_version: version,
                });
            }
        }
    }
    shots
}

/// The user scanned the book again (session 3) into the same book as
/// session 1. Each page's text comes from the newest pipeline's shots only;
/// the old shots still group with their pages. Page 5 (a chapter opener,
/// read cleanly, top and bottom seen) is done without "show the rest".
#[test]
#[ignore = "needs local recorded fixtures"]
fn rescan_into_the_same_book() {
    let Some(dir) = book_dir() else { return };
    if !dir.join("session-3").is_dir() {
        return;
    }
    let shots = both_sessions(&dir);
    let book = solve(&shots, &[]);
    let complete = completeness(&book);
    let version = |id: i64| {
        shots
            .iter()
            .find(|o| o.id == id)
            .map_or(0, |o| o.pipeline_version)
    };
    for page in book.pages() {
        let coverage = page_coverage(page, &shots, complete.get(&page.key));
        let unclear = page.lines.iter().filter(|l| !l.is_clean()).count();
        println!(
            "page {:?} members {:?} lines {} unclear {unclear} top {} bottom {} completeness {:?} done {} where {:?}",
            page.label.map(|l| l.value),
            page.members,
            page.lines.len(),
            page.top_seen,
            page.bottom_seen,
            complete.get(&page.key).map(|c| c.fraction),
            coverage.done,
            coverage.where_missing
        );
        // Text only from the newest pipeline's shots of the page.
        let newest = page
            .members
            .iter()
            .map(|id| version(*id))
            .max()
            .unwrap_or(0);
        for line in &page.lines {
            assert!(
                line.readings
                    .iter()
                    .all(|r| version(r.observation) == newest),
                "{line:?}"
            );
        }
    }
    for (number, shot) in [(5, 22), (6, 29), (7, 31)] {
        let page = book.page_of(shot).expect("page");
        let fused = page.text();
        if let Some(truth) = truth(&dir, number) {
            println!("page {number} WER {:.4}", wer(&truth, &fused));
        }
    }
    let page_7 = book.page_of(31).expect("page 7");
    assert!(page_7.members.contains(&14) && page_7.members.contains(&15));
    assert!(!page_7.text().contains("extreme |"), "{}", page_7.text());
    if let Some(truth) = truth(&dir, 7) {
        // Its residual errors are first letters both session-3 shots lost
        // at the curled inner margin (lines still cut, page not done).
        assert!(wer(&truth, &page_7.text()) <= 0.02);
    }
    let page_5 = book.page_of(22).expect("page 5");
    assert!(page_5.members.contains(&1), "{:?}", page_5.members);
    assert!(page_5.top_seen && page_5.bottom_seen);
    let coverage = page_coverage(page_5, &shots, complete.get(&page_5.key));
    assert!(coverage.done, "{coverage:?}");
    assert!(complete.get(&page_5.key).is_none_or(|c| c.fraction >= 1.0));
}

/// The phone's current pipeline (straightened pages, `eng_fast`), replayed
/// over sessions 1 and 3 (`replayed/fast-session-N`, with the fast margin
/// pass's page numbers from the events). Heavily smeared hand and blur shots
/// misread their number (shot 10: "3", shot 16: "4") yet share many lines
/// with their page in order: they join it, and no shot makes a junk page.
#[test]
#[ignore = "needs local recorded fixtures"]
fn current_pipeline_groups_every_shot() {
    let Some(dir) = book_dir() else { return };
    let expected: [(&str, &[&[i64]]); 2] = [
        (
            "replayed/fast-session-1",
            &[
                &[1, 2, 3, 4, 5, 6, 7, 8],
                &[10, 11, 12, 13],
                &[14, 15],
                &[16, 17],
                &[18, 19],
            ],
        ),
        (
            "replayed/fast-session-3",
            &[
                &[1, 2, 3, 4, 5, 6],
                &[7, 8, 9, 10],
                &[11, 12],
                &[13, 14, 15, 16, 17, 18, 19, 20],
                &[21, 22, 23, 24],
            ],
        ),
    ];
    for (sessions, pages) in expected {
        if !dir.join(sessions).is_dir() {
            continue;
        }
        let shots = session_in(&dir, sessions);
        let unreadable: Vec<i64> = shots
            .iter()
            .filter(|o| bocr_ordering::is_unreadable(o))
            .map(|o| o.id)
            .collect();
        let book = solve(&shots, &[]);
        let complete = completeness(&book);
        println!(
            "{sessions}: unreadable {unreadable:?} unplaced {:?}",
            book.unplaced
        );
        for page in book.pages() {
            let coverage = page_coverage(page, &shots, complete.get(&page.key));
            println!(
                "  page {:?} members {:?} lines {} unclear {} done {}",
                page.label.map(|l| l.value),
                page.members,
                page.lines.len(),
                page.lines.iter().filter(|l| !l.is_clean()).count(),
                coverage.done
            );
        }
        for members in pages {
            assert_eq!(
                book.page_of(members[0]).map(|p| p.members.clone()),
                Some(members.to_vec()),
                "{sessions}"
            );
        }
        // Only stray shots with no readable text are set aside: session 1's
        // shot 9 is a motion-blurred photo of the desk (no lines at all).
        let expected: &[i64] = if sessions.contains("session-1") {
            &[9]
        } else {
            &[]
        };
        assert_eq!(book.unplaced, expected, "{sessions}");
        for (number, shot) in [(5, 1), (6, pages[1][1]), (7, pages[2][0])] {
            if let (Some(truth), Some(page)) = (truth(&dir, number), book.page_of(shot)) {
                println!("  page {number} WER {:.4}", wer(&truth, &page.text()));
            }
        }
    }
}

/// Session 4 (the phone's own readings, hand-on-page) into the same book
/// as sessions 1 and 3 (older pipelines: grouping and labels only). Page 6
/// was shot 7 times with the hand in different places on a tilted, curled
/// page: the parts of each printed line join their own line only (no "This
/// is not the are evil"), the page fuses to its 40 lines, and with nothing
/// unseen it is done (lines seen clearly but still suspect are listed, not
/// shaded).
#[test]
#[ignore = "needs local recorded fixtures"]
fn fourth_session_page_6() {
    let Some(dir) = book_dir() else { return };
    if !dir.join("session-4").is_dir() {
        return;
    }
    let shots = sessions_book(
        &dir,
        &[
            (1, "session-1", 0),
            (3, "session-3", 0),
            (4, "session-4", 3),
        ],
    );
    let book = solve(&shots, &[]);
    let complete = completeness(&book);
    for page in book.pages() {
        let coverage = page_coverage(page, &shots, complete.get(&page.key));
        println!(
            "page {:?} members {:?} lines {} unclear {} done {} missing {} where {:?} unreadable {:?}",
            page.label.map(|l| l.value),
            page.members,
            page.lines.len(),
            page.lines.iter().filter(|l| !l.is_clean()).count(),
            coverage.done,
            coverage.missing.len(),
            coverage.where_missing,
            coverage.unreadable_lines
        );
    }
    let page = book.page_of(46).expect("page 6");
    for id in [10, 13, 27, 30, 46, 52] {
        assert!(page.members.contains(&id), "{:?}", page.members);
    }
    let text = page.text();
    for bad in ["the are evil", "bed of Orthodox teaching", "men, The (325)"] {
        assert!(!text.contains(bad), "{text}");
    }
    if let Some(truth) = truth(&dir, 6) {
        let printed = truth.lines().filter(|line| !line.trim().is_empty()).count();
        assert!(page.lines.len().abs_diff(printed) <= 1, "{text}");
        let fused_wer = wer(&truth, &text);
        println!("page 6 WER {fused_wer:.4}");
        assert!(fused_wer <= 0.015, "{fused_wer}\n{text}");
    }
    let coverage = page_coverage(page, &shots, complete.get(&page.key));
    assert!(coverage.done, "{coverage:?}");
    assert!(coverage.missing.is_empty());
    for (shot, done) in [(40, true), (54, true)] {
        let page = book.page_of(shot).expect("page");
        let coverage = page_coverage(page, &shots, complete.get(&page.key));
        assert_eq!(coverage.done, done, "page of {shot}: {coverage:?}");
    }
}
