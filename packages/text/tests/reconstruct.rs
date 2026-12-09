#![allow(clippy::unwrap_used, clippy::missing_panics_doc)]

use std::collections::BTreeMap;

use bocr_ocr_models::{PageLabel, QualityGrade};
use bocr_ordering_models::{
    FusedLine, MissingKind, OrderedBook, PageKey, PageSlot, Placement, Slot,
};
use bocr_text::{page_text, reconstruct, sentence_index_at};
use bocr_text_models::{Block, BookText, TextAnchor};

fn page(key: PageKey, label: u32, lines: &[&str]) -> Slot {
    Slot::Page(PageSlot {
        key,
        members: vec![key],
        best: key,
        label: Some(PageLabel::arabic(label)),
        label_inferred: false,
        placement: Placement::Number,
        confidence: 1.0,
        grade: QualityGrade::Good,
        lines: lines
            .iter()
            .enumerate()
            .map(|(index, text)| FusedLine {
                text: (*text).to_owned(),
                confidence: 90.0,
                source: key,
                source_line: u32::try_from(index).unwrap(),
                plausibility: 1.0,
                suspect: false,
                cut_start: false,
                cut_end: false,
                readings: Vec::new(),
            })
            .collect(),
        suspect_lines: 0,
        top_seen: false,
        bottom_seen: false,
    })
}

fn missing(label: u32, acknowledged: bool) -> Slot {
    Slot::Missing {
        label: PageLabel::arabic(label),
        kind: MissingKind::LikelyText,
        acknowledged,
    }
}

fn build(slots: Vec<Slot>) -> (OrderedBook, BookText) {
    let book = OrderedBook {
        slots,
        issues: Vec::new(),
        unplaced: Vec::new(),
    };
    let text = reconstruct(&book, "Test Book", Some("A. Writer"), &BTreeMap::new());
    (book, text)
}

fn paragraphs(text: &BookText) -> Vec<String> {
    text.chapters
        .iter()
        .flat_map(|chapter| &chapter.blocks)
        .filter_map(|block| match block {
            Block::Paragraph(paragraph) => Some(paragraph.text()),
            _ => None,
        })
        .collect()
}

/// Renders the book compactly for snapshots and assertions.
fn render(text: &BookText) -> String {
    let mut out = String::new();
    for chapter in &text.chapters {
        out.push_str(&format!(
            "## {} (page {:?})\n",
            chapter.title.as_deref().unwrap_or("<untitled>"),
            chapter.start_page
        ));
        for block in &chapter.blocks {
            match block {
                Block::Paragraph(paragraph) => {
                    out.push_str(&format!("P{:?}\n", paragraph.pages));
                    for sentence in &paragraph.sentences {
                        out.push_str(&format!(
                            "  [{}@{}] {}\n",
                            sentence.anchor.page, sentence.anchor.offset, sentence.text
                        ));
                    }
                }
                Block::Gap(gap) => out.push_str(&format!(
                    "GAP {} acknowledged={}\n",
                    gap.label, gap.acknowledged
                )),
                Block::SceneBreak => out.push_str("* * *\n"),
            }
        }
    }
    out
}

/// Asserts every sentence anchor points at the sentence's first word.
fn assert_anchors(book: &OrderedBook, text: &BookText, edits: &BTreeMap<PageKey, String>) {
    for sentence in text.sentences() {
        let page_text = edits
            .get(&sentence.anchor.page)
            .cloned()
            .unwrap_or_else(|| {
                page_text(
                    book.pages()
                        .find(|page| page.key == sentence.anchor.page)
                        .unwrap(),
                )
            });
        let from: String = page_text
            .chars()
            .skip(sentence.anchor.offset as usize)
            .collect();
        let first_word = sentence.text.split(' ').next().unwrap();
        let first_word = first_word.trim_end_matches(|c: char| !c.is_alphanumeric());
        let first_word: String = first_word.chars().take(4).collect();
        assert!(
            from.starts_with(&first_word),
            "anchor {:?} -> {from:?} does not start with {first_word:?}",
            sentence.anchor
        );
    }
}

const FULL: &str = "The quick brown fox jumps over the lazy dog again and again";

#[test]
fn page_text_normalizes_whitespace_and_drops_empty_lines() {
    let Slot::Page(slot) = page(1, 1, &["  Hello   world ", "   ", "the\tﬁnal  line"]) else {
        unreachable!()
    };
    assert_eq!(page_text(&slot), "Hello world\nthe final line");
}

#[test]
fn dehyphenates_dictionary_words_and_keeps_compounds() {
    let (book, text) = build(vec![page(
        1,
        1,
        &[
            "He walked toward the light-",
            "house and found a well-",
            "known face, a self-",
            "contained man, and a contin-",
            "ued story of the Anglo-",
            "Saxon kings from 1914-",
            "1918 with a soft\u{AD}",
            "ware hum and a pause—",
            "then silence.",
        ],
    )]);
    assert_eq!(
        paragraphs(&text),
        vec![
            "He walked toward the lighthouse and found a well-known face, a self-contained man, \
             and a continued story of the Anglo-Saxon kings from 1914-1918 with a software hum \
             and a pause—then silence."
        ]
    );
    assert_anchors(&book, &text, &BTreeMap::new());
}

#[test]
fn dehyphenates_across_page_break_and_continues_paragraph() {
    let (book, text) = build(vec![
        page(1, 10, &[FULL, FULL, "and at last he saw the old light-"]),
        page(
            2,
            11,
            &[
                "house standing on the cliff, alone.",
                "Next one starts here and",
                "ends.",
            ],
        ),
    ]);
    let paragraphs = paragraphs(&text);
    assert_eq!(paragraphs.len(), 2, "{paragraphs:?}");
    assert!(paragraphs[0].ends_with("the old lighthouse standing on the cliff, alone."));
    let Block::Paragraph(first) = &text.chapters[0].blocks[0] else {
        panic!()
    };
    assert_eq!(first.pages, vec![1, 2]);
    assert_anchors(&book, &text, &BTreeMap::new());
}

#[test]
fn paragraph_ends_on_short_terminal_line_and_page_end() {
    let (_, text) = build(vec![
        page(
            1,
            1,
            &[
                FULL,
                FULL,
                FULL,
                "the end of it.",
                FULL,
                FULL,
                "and that was all.",
            ],
        ),
        page(2, 2, &[FULL, "done."]),
    ]);
    let paragraphs = paragraphs(&text);
    assert_eq!(paragraphs.len(), 3, "{paragraphs:?}");
    // A full-width last line does not end the paragraph across the break.
    let (_, text) = build(vec![
        page(
            1,
            1,
            &[
                FULL,
                FULL,
                "The quick brown fox jumps over the lazy dog again and again.",
            ],
        ),
        page(2, 2, &["and so it went on.", FULL]),
    ]);
    assert_eq!(paragraphs_len(&text), 2);
}

fn paragraphs_len(text: &BookText) -> usize {
    paragraphs(text).len()
}

#[test]
fn dialogue_lines_form_their_own_paragraphs() {
    let (book, text) = build(vec![page(
        1,
        1,
        &[
            FULL,
            FULL,
            FULL,
            FULL,
            "and the end.",
            "“Where are you going?” she asked him.",
            "“Out.”",
            "“Stop!” he cried, and Mr. Smith turned back to the house where",
            "they had lived for years.",
            "“Fine,” she said. “Go.”",
        ],
    )]);
    let paragraphs = paragraphs(&text);
    assert_eq!(paragraphs.len(), 5, "{paragraphs:?}");
    assert_eq!(
        paragraphs[3],
        "“Stop!” he cried, and Mr. Smith turned back to the house where they had lived for years."
    );
    let sentences: Vec<&str> = text.sentences().map(|s| s.text.as_str()).collect();
    assert!(sentences.contains(&"“Fine,” she said."));
    assert!(sentences.contains(&"“Go.”"));
    assert!(sentences.contains(
        &"“Stop!” he cried, and Mr. Smith turned back to the house where they had lived for years."
    ));
    assert_anchors(&book, &text, &BTreeMap::new());
}

#[test]
fn sentence_segmentation_handles_abbreviations_and_initials() {
    let (book, text) = build(vec![page(
        1,
        1,
        &[
            "Dr. Watson met Mrs. Hudson at St. Paul's, e.g. near the",
            "river. J. R. R. Tolkien wrote see p. 5 of the book. It was",
            "late... Then they left! Did they? Yes.",
        ],
    )]);
    let sentences: Vec<&str> = text.sentences().map(|s| s.text.as_str()).collect();
    assert_eq!(
        sentences,
        vec![
            "Dr. Watson met Mrs. Hudson at St. Paul's, e.g. near the river.",
            "J. R. R. Tolkien wrote see p. 5 of the book.",
            "It was late...",
            "Then they left!",
            "Did they?",
            "Yes.",
        ]
    );
    assert_anchors(&book, &text, &BTreeMap::new());
    let first = text.sentences().nth(1).unwrap();
    assert_eq!(
        first.anchor,
        TextAnchor {
            page: 1,
            offset: 63
        }
    );
    assert!((first.confidence - 90.0).abs() < 1e-3);
}

#[test]
fn chapter_heading_variants() {
    let cases: &[(&[&str], &str)] = &[
        (&["Chapter 3", FULL, "done."], "Chapter 3"),
        (&["CHAPTER III", FULL, "done."], "CHAPTER III"),
        (&["CHAPTER", "XII", FULL, "done."], "CHAPTER XII"),
        (&["III", FULL, "done."], "III"),
        (&["12", FULL, "done."], "12"),
        (&["Part One", FULL, "done."], "Part One"),
        (&["Chapter Twenty-One", FULL, "done."], "Chapter Twenty-One"),
        (
            &["Chapter 3: The  Storm", FULL, "done."],
            "Chapter 3: The Storm",
        ),
        (
            &["Chapter 3", "The Storm", FULL, "done."],
            "Chapter 3: The Storm",
        ),
        (
            &["III", "The Storm of the Century", FULL, "done."],
            "III. The Storm of the Century",
        ),
        (&["Prologue", FULL, "done."], "Prologue"),
        (&["The Boy Who Lived", FULL, "done."], "The Boy Who Lived"),
    ];
    for (lines, title) in cases {
        let (_, text) = build(vec![
            page(1, 1, &[FULL, "front matter."]),
            page(2, 2, lines),
        ]);
        assert_eq!(text.chapters.len(), 2, "{lines:?}: {}", render(&text));
        assert_eq!(text.chapters[0].title, None);
        assert_eq!(text.chapters[0].start_page, Some(1));
        assert_eq!(text.chapters[1].title.as_deref(), Some(*title), "{lines:?}");
        assert_eq!(text.chapters[1].start_page, Some(2));
        assert_eq!(paragraphs(&text).len(), 2, "{lines:?}");
    }
}

#[test]
fn no_false_chapter_headings() {
    let cases: &[&[&str]] = &[
        // Continues a paragraph from the previous page.
        &["The Old Mill", FULL, "done."],
        // Body text that merely starts with a keyword.
        &[
            "Chapter one of my life began in a small town by the river",
            "done.",
        ],
        // Page number leaked into the body.
        &["2", FULL, "done."],
        // A sentence.
        &["“Hello there.”", FULL, "done."],
    ];
    for (index, lines) in cases.iter().enumerate() {
        let first: &[&str] = if index == 0 {
            &[FULL, FULL]
        } else {
            &[FULL, "front."]
        };
        let (_, text) = build(vec![page(1, 1, first), page(2, 2, lines)]);
        assert_eq!(text.chapters.len(), 1, "{lines:?}: {}", render(&text));
    }
}

#[test]
fn heading_only_page_keeps_empty_titled_chapter() {
    let (_, text) = build(vec![
        page(1, 1, &["Part One", "The Beginning"]),
        page(2, 2, &["Chapter 1", FULL, FULL, FULL, FULL, "done."]),
    ]);
    let titles: Vec<_> = text.chapters.iter().map(|c| c.title.clone()).collect();
    assert_eq!(
        titles,
        vec![
            Some("Part One: The Beginning".to_owned()),
            Some("Chapter 1".to_owned())
        ],
        "{}",
        render(&text)
    );
}

#[test]
fn scene_breaks() {
    for ornament in ["* * *", "***", "#", "~", "⁂"] {
        let (_, text) = build(vec![page(
            1,
            1,
            &[FULL, "the end.", ornament, FULL, "again.", ornament],
        )]);
        let blocks = &text.chapters[0].blocks;
        assert_eq!(blocks.len(), 3, "{ornament}: {}", render(&text));
        assert!(matches!(blocks[1], Block::SceneBreak));
    }
}

#[test]
fn gaps_split_paragraphs() {
    let (_, text) = build(vec![
        page(1, 1, &[FULL, FULL]),
        missing(2, false),
        page(3, 3, &[FULL, "and then it ended."]),
        missing(4, true),
    ]);
    let blocks = &text.chapters[0].blocks;
    assert_eq!(blocks.len(), 4, "{}", render(&text));
    assert!(matches!(&blocks[1], Block::Gap(gap) if gap.label == "2" && !gap.acknowledged));
    assert!(matches!(&blocks[3], Block::Gap(gap) if gap.label == "4" && gap.acknowledged));
    assert_eq!(text.pages.len(), 2);
    assert_eq!(text.pages[1].label.as_deref(), Some("3"));
}

#[test]
fn edits_override_page_text() {
    let book = OrderedBook {
        slots: vec![
            page(1, 1, &["Tbe qnick fox.", FULL]),
            page(2, 2, &["Second page here."]),
        ],
        issues: Vec::new(),
        unplaced: Vec::new(),
    };
    let edits = BTreeMap::from([(1, "The quick fox.\n  Edited   second line.".to_owned())]);
    let text = reconstruct(&book, "T", None, &edits);
    let sentences: Vec<_> = text.sentences().collect();
    assert_eq!(sentences[0].text, "The quick fox.");
    assert_eq!(sentences[1].text, "Edited second line.");
    assert_eq!(
        sentences[1].anchor,
        TextAnchor {
            page: 1,
            offset: 17
        }
    );
    assert!((sentences[0].confidence - 100.0).abs() < 1e-3);
    assert_anchors(&book, &text, &edits);
}

#[test]
fn sentence_index_at_finds_containing_or_next() {
    let (_, text) = build(vec![
        page(1, 1, &["One sentence here. Another one", "follows it."]),
        page(2, 2, &["Third sentence. Fourth."]),
    ]);
    let at = |page, offset| sentence_index_at(&text, TextAnchor { page, offset });
    assert_eq!(at(1, 0), Some(0));
    assert_eq!(at(1, 5), Some(0));
    assert_eq!(at(1, 19), Some(1));
    assert_eq!(at(1, 40), Some(1));
    assert_eq!(at(2, 0), Some(2));
    assert_eq!(at(2, 17), Some(3));
    assert_eq!(at(2, 100), Some(3));
    assert_eq!(at(99, 0), None);
}

#[test]
fn sample_chapter_snapshot() {
    let (book, text) = build(vec![
        page(1, 1, &["THE LIGHTHOUSE", "by A. Writer"]),
        page(
            2,
            2,
            &[
                "Chapter 1",
                "The Keeper",
                "Mr. Abernathy had kept the light on Gull Rock for",
                "thirty years, and in all that time he had never once let",
                "it go dark. He was a well-",
                "known figure in the village, though few had spoken",
                "with him.",
                "“Will you come down for the festival?” asked the",
                "postmaster, as he did every year.",
                "“No.”",
                "* * *",
                "The storm came on the third night of Novem-",
            ],
        ),
        page(
            3,
            3,
            &[
                "ber. Waves broke over the rock and the old light-",
                "house shook to its foundations.",
            ],
        ),
        missing(4, false),
        page(
            5,
            5,
            &[
                "Chapter 2",
                "In the morning the sea was calm.",
                "It was over.",
            ],
        ),
    ]);
    assert_anchors(&book, &text, &BTreeMap::new());
    insta::assert_snapshot!(render(&text));
}
