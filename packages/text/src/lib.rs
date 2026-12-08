#![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

//! Page-to-book text reconstruction for bocr.
//!
//! [`reconstruct`] turns an [`OrderedBook`] (pages of fused OCR body lines,
//! plus gaps) into a [`BookText`]: chapters of paragraphs of sentences, with
//! words dehyphenated across line and page breaks. Every sentence carries a
//! [`TextAnchor`] into its start page's cleaned text ([`page_text`], or the
//! user's edited text for that page).
//!
//! The fused lines carry only text and confidence, so every layout decision
//! (paragraph ends, headings, scene breaks) is made from text cues: line
//! length relative to the book's typical full line, terminal punctuation,
//! dialogue quotes and capitalization.

use std::collections::BTreeMap;

use bocr_ordering_models::{OrderedBook, PageKey, PageSlot, Slot};
use bocr_text_models::{
    Block, BookText, Chapter, Gap, PageMarker, Paragraph, Sentence, TextAnchor,
};
use unicode_segmentation::UnicodeSegmentation;

/// A line ending a sentence and shorter than this fraction of the book's
/// typical full line ends its paragraph.
const SHORT_LINE_RATIO: f32 = 0.8;

/// Percentile of the book's line lengths taken as the "full line" length.
/// Book-wide because every page shares the same text measure, and single
/// pages of dialogue have too few full lines.
const TYPICAL_PERCENTILE: usize = 80;

/// Fallback typical line length (characters) for books with no lines.
const DEFAULT_TYPICAL: usize = 60;

/// Confidence given to user-edited lines.
const EDITED_CONFIDENCE: f32 = 100.0;

/// Longest heading line, in characters.
const MAX_HEADING_CHARS: usize = 60;

/// Most words in a heading line.
const MAX_HEADING_WORDS: usize = 8;

/// Closing quotes and brackets that may follow sentence punctuation.
const CLOSERS: &[char] = &['"', '\'', '”', '’', '»', '›', ')', ']'];

/// Opening quotes and brackets that may precede a word.
const OPENERS: &[char] = &['"', '\'', '“', '‘', '«', '‹', '„', '(', '['];

/// Characters that make up scene-break ornaments.
const SCENE_BREAK_CHARS: &[char] = &[
    '*', '∗', '#', '~', '•', '·', '⁂', '❦', '❧', '◆', '◇', '♦', '†', '§', '✻', '✽', '—', '–', '-',
    '_', '=', '+', '○', '●', '×',
];

/// Abbreviations that never end a sentence (lowercase, with the period).
const ABBREVIATIONS: &[&str] = &[
    "mr.", "mrs.", "ms.", "messrs.", "dr.", "st.", "mt.", "prof.", "rev.", "hon.", "capt.", "col.",
    "gen.", "lt.", "sgt.", "cpl.", "gov.", "sen.", "rep.", "fr.", "sr.", "jr.", "mme.", "mlle.",
    "e.g.", "i.e.", "cf.", "vs.", "viz.", "approx.",
];

/// Abbreviations that do not end a sentence when a number follows.
const NUMBER_ABBREVIATIONS: &[&str] = &[
    "no.", "nos.", "vol.", "p.", "pp.", "fig.", "ch.", "art.", "sec.", "op.",
];

/// Heading keywords that take a number ("Chapter 3", "Part One").
const NUMBERED_KEYWORDS: &[&str] = &["chapter", "chap", "part", "book", "volume", "act"];

/// Heading keywords that stand alone ("Prologue").
const STANDALONE_KEYWORDS: &[&str] = &[
    "prologue",
    "epilogue",
    "interlude",
    "introduction",
    "preface",
    "foreword",
    "afterword",
    "prelude",
    "postscript",
    "appendix",
    "acknowledgments",
    "acknowledgements",
    "dedication",
    "contents",
];

/// Lowercase words allowed inside a Title-Case heading.
const SMALL_WORDS: &[&str] = &[
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into", "nor", "of", "on",
    "or", "the", "to", "upon", "with",
];

const ONES: &[&str] = &[
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const TENS: &[&str] = &[
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

/// The page's cleaned text: the coordinate space for [`TextAnchor`] offsets.
///
/// Each fused line is whitespace-normalized (runs of whitespace become one
/// space, ends trimmed) and typographic ligatures (`ﬁ`, `ﬂ`, ...) are
/// expanded; lines that end up empty are dropped, and the rest are joined by
/// `'\n'`. Deterministic.
#[must_use]
pub fn page_text(slot: &PageSlot) -> String {
    clean_lines(slot)
        .into_iter()
        .map(|(text, _)| text)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Reconstructs the book's text from its ordered pages.
///
/// `edits` maps a page key to replacement text for that page (user edits);
/// it is used instead of [`page_text`] for that page, and sentence anchors on
/// that page index into the edited text. Edited lines get confidence 100.
#[must_use]
pub fn reconstruct(
    book: &OrderedBook,
    title: &str,
    author: Option<&str>,
    edits: &BTreeMap<PageKey, String>,
) -> BookText {
    let items: Vec<Item> = book
        .slots
        .iter()
        .map(|slot| match slot {
            Slot::Page(page) => Item::Page(build_page(page, edits.get(&page.key))),
            Slot::Missing {
                label,
                acknowledged,
                ..
            } => Item::Gap(Gap {
                label: label.to_string(),
                acknowledged: *acknowledged,
            }),
        })
        .collect();

    let book_typical = typical_length(
        items
            .iter()
            .filter_map(|item| match item {
                Item::Page(page) => Some(page.lines.iter()),
                Item::Gap(_) => None,
            })
            .flatten(),
    )
    .unwrap_or(DEFAULT_TYPICAL);

    let mut builder = Builder::new();
    for (index, item) in items.iter().enumerate() {
        match item {
            Item::Gap(gap) => {
                builder.flush_paragraph();
                builder.push_block(Block::Gap(gap.clone()));
            }
            Item::Page(page) => {
                let next_page_first = match items.get(index + 1) {
                    Some(Item::Page(next)) => next.lines.first(),
                    _ => None,
                };
                builder.page(page, next_page_first, book_typical);
            }
        }
    }
    let chapters = builder.finish();

    let pages = book
        .pages()
        .map(|page| PageMarker {
            page: page.key,
            label: page.label.map(|label| label.to_string()),
        })
        .collect();

    let text = BookText {
        title: title.to_owned(),
        author: author.map(str::to_owned),
        chapters,
        pages,
    };
    log::debug!(
        "text.reconstruct pages={} chapters={} sentences={}",
        text.pages.len(),
        text.chapters.len(),
        text.sentences().count()
    );
    text
}

/// Index into [`BookText::sentences`] of the sentence containing the anchor,
/// or the nearest sentence after it.
///
/// A sentence contains an anchor when it is the last sentence starting at or
/// before it, and it starts on the anchor's page or the page just before it
/// (sentences continue across one page break). Returns `None` when the
/// anchor's page is not in the book or no sentence starts at or after it.
#[must_use]
pub fn sentence_index_at(book: &BookText, anchor: TextAnchor) -> Option<usize> {
    let page_index: BTreeMap<PageKey, usize> = book
        .pages
        .iter()
        .enumerate()
        .map(|(index, marker)| (marker.page, index))
        .collect();
    let target_page = *page_index.get(&anchor.page)?;
    let target = (target_page, anchor.offset);
    let positions: Vec<(usize, u32)> = book
        .sentences()
        .map(|sentence| {
            (
                page_index
                    .get(&sentence.anchor.page)
                    .copied()
                    .unwrap_or(usize::MAX),
                sentence.anchor.offset,
            )
        })
        .collect();
    let after = positions.partition_point(|position| *position <= target);
    if after > 0 {
        let (page, _) = positions[after - 1];
        if page == target_page || page + 1 == target_page {
            return Some(after - 1);
        }
    }
    (after < positions.len()).then_some(after)
}

/// One word with its position in its page's cleaned text.
#[derive(Clone, Debug)]
struct Word {
    text: String,
    page: PageKey,
    offset: u32,
    confidence: f32,
}

/// One non-empty line of a page.
#[derive(Clone, Debug)]
struct Line {
    words: Vec<Word>,
    /// Length in characters of the whitespace-normalized line.
    chars: usize,
}

impl Line {
    fn text(&self) -> String {
        self.words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn first(&self) -> &str {
        self.words.first().map_or("", |word| word.text.as_str())
    }

    fn last(&self) -> &str {
        self.words.last().map_or("", |word| word.text.as_str())
    }
}

struct PageLines {
    key: PageKey,
    label: Option<String>,
    lines: Vec<Line>,
}

enum Item {
    Page(PageLines),
    Gap(Gap),
}

/// Normalized non-empty lines of a slot with their confidences.
fn clean_lines(slot: &PageSlot) -> Vec<(String, f32)> {
    slot.lines
        .iter()
        .filter_map(|line| {
            let expanded = expand_ligatures(&line.text);
            let normalized = expanded.split_whitespace().collect::<Vec<_>>().join(" ");
            (!normalized.is_empty()).then_some((normalized, line.confidence))
        })
        .collect()
}

fn expand_ligatures(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'ﬀ' => out.push_str("ff"),
            'ﬁ' => out.push_str("fi"),
            'ﬂ' => out.push_str("fl"),
            'ﬃ' => out.push_str("ffi"),
            'ﬄ' => out.push_str("ffl"),
            'ﬅ' | 'ﬆ' => out.push_str("st"),
            _ => out.push(c),
        }
    }
    out
}

fn build_page(slot: &PageSlot, edit: Option<&String>) -> PageLines {
    let (text, confidences) = edit.map_or_else(
        || {
            let lines = clean_lines(slot);
            let confidences = lines.iter().map(|(_, confidence)| *confidence).collect();
            let text = lines
                .into_iter()
                .map(|(text, _)| text)
                .collect::<Vec<_>>()
                .join("\n");
            (text, confidences)
        },
        |edit| (edit.clone(), Vec::new()),
    );
    let mut lines = Vec::new();
    let mut base = 0usize;
    for (index, raw) in text.split('\n').enumerate() {
        let confidence = confidences.get(index).copied().unwrap_or(EDITED_CONFIDENCE);
        let words = tokenize(raw, base, slot.key, confidence);
        base += raw.chars().count() + 1;
        if words.is_empty() {
            continue;
        }
        let chars = words
            .iter()
            .map(|word| word.text.chars().count())
            .sum::<usize>()
            + words.len()
            - 1;
        lines.push(Line { words, chars });
    }
    PageLines {
        key: slot.key,
        label: slot.label.map(|label| label.to_string()),
        lines,
    }
}

fn tokenize(line: &str, base: usize, page: PageKey, confidence: f32) -> Vec<Word> {
    let mut words = Vec::new();
    let mut current: Option<(usize, String)> = None;
    let mut push = |current: &mut Option<(usize, String)>| {
        if let Some((offset, text)) = current.take() {
            words.push(Word {
                text,
                page,
                offset: u32::try_from(offset).unwrap_or(u32::MAX),
                confidence,
            });
        }
    };
    for (index, c) in line.chars().enumerate() {
        if c.is_whitespace() {
            push(&mut current);
        } else {
            current
                .get_or_insert_with(|| (base + index, String::new()))
                .1
                .push(c);
        }
    }
    push(&mut current);
    words
}

/// The "full line" length of a set of lines (a high percentile of lengths).
fn typical_length<'a>(lines: impl Iterator<Item = &'a Line>) -> Option<usize> {
    let mut lengths: Vec<usize> = lines.map(|line| line.chars).collect();
    if lengths.is_empty() {
        return None;
    }
    lengths.sort_unstable();
    Some(lengths[(lengths.len() - 1) * TYPICAL_PERCENTILE / 100])
}

/// Accumulates chapters, blocks and the open paragraph while walking pages.
struct Builder {
    chapters: Vec<Chapter>,
    current: Chapter,
    paragraph: Vec<Line>,
}

impl Builder {
    const fn new() -> Self {
        Self {
            chapters: Vec::new(),
            current: Chapter {
                title: None,
                start_page: None,
                blocks: Vec::new(),
            },
            paragraph: Vec::new(),
        }
    }

    fn push_block(&mut self, block: Block) {
        if matches!(block, Block::SceneBreak)
            && matches!(self.current.blocks.last(), None | Some(Block::SceneBreak))
        {
            return;
        }
        self.current.blocks.push(block);
    }

    fn flush_paragraph(&mut self) {
        let words = join_lines(std::mem::take(&mut self.paragraph));
        if words.is_empty() {
            return;
        }
        let mut pages: Vec<PageKey> = Vec::new();
        for word in &words {
            if pages.last() != Some(&word.page) {
                pages.push(word.page);
            }
        }
        let sentences = segment(&words);
        self.current
            .blocks
            .push(Block::Paragraph(Paragraph { sentences, pages }));
    }

    fn close_chapter(&mut self, next: Chapter) {
        self.flush_paragraph();
        let mut previous = std::mem::replace(&mut self.current, next);
        while matches!(previous.blocks.last(), Some(Block::SceneBreak)) {
            previous.blocks.pop();
        }
        if previous.title.is_some() || !previous.blocks.is_empty() {
            self.chapters.push(previous);
        }
    }

    fn page(&mut self, page: &PageLines, next_page_first: Option<&Line>, typical: usize) {
        if self.current.start_page.is_none() {
            self.current.start_page = Some(page.key);
        }
        let heading = detect_heading(
            &page.lines,
            page.label.as_deref(),
            typical,
            self.paragraph.is_empty(),
        );
        let start = heading.map_or(0, |(title, used)| {
            log::debug!("text.chapter page={} title={title:?}", page.key);
            self.close_chapter(Chapter {
                title: Some(title),
                start_page: Some(page.key),
                blocks: Vec::new(),
            });
            used
        });
        for (index, line) in page.lines.iter().enumerate().skip(start) {
            if is_scene_break(line) {
                self.flush_paragraph();
                self.push_block(Block::SceneBreak);
                continue;
            }
            self.paragraph.push(line.clone());
            let next = page.lines.get(index + 1).or(next_page_first);
            if ends_paragraph(line, next, typical) {
                self.flush_paragraph();
            }
        }
    }

    fn finish(mut self) -> Vec<Chapter> {
        self.close_chapter(Chapter {
            title: None,
            start_page: None,
            blocks: Vec::new(),
        });
        self.chapters
    }
}

/// Whether `line` is the last line of its paragraph.
fn ends_paragraph(line: &Line, next: Option<&Line>, typical: usize) -> bool {
    let last = line.last();
    if !ends_sentence(last) {
        return false;
    }
    if next.is_some_and(|next| starts_lowercase(next.first())) {
        return false;
    }
    #[allow(clippy::cast_precision_loss)] // line lengths are small
    if (line.chars as f32) < SHORT_LINE_RATIO * typical as f32 {
        return true;
    }
    // Dialogue: a closing quote at the end of one line and an opening quote
    // at the start of the next almost always change speaker.
    last.ends_with(['"', '”', '’', '\'', '»'])
        && next.is_some_and(|next| next.first().starts_with(['"', '“', '‘', '\'', '«', '„']))
}

fn ends_sentence(word: &str) -> bool {
    let core = word.trim_end_matches(CLOSERS);
    core.ends_with(['.', '!', '?', '…'])
        || (core.len() < word.len() && core.ends_with(['—', '–', '-']))
}

fn starts_lowercase(word: &str) -> bool {
    word.trim_start_matches(OPENERS)
        .chars()
        .next()
        .is_some_and(char::is_lowercase)
}

fn is_scene_break(line: &Line) -> bool {
    line.chars <= 15
        && line
            .words
            .iter()
            .all(|word| word.text.chars().all(|c| SCENE_BREAK_CHARS.contains(&c)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeadingKind {
    /// "CHAPTER" alone; the number is on the next line.
    KeywordOnly,
    /// "Chapter 3", "Part One", "Prologue", "Chapter 3: The Storm".
    Labelled,
    /// "3", "III", "Three".
    Numeral,
}

/// Detects a chapter heading at the top of a page. Returns the title and the
/// number of lines it uses.
fn detect_heading(
    lines: &[Line],
    label: Option<&str>,
    typical: usize,
    after_paragraph_end: bool,
) -> Option<(String, usize)> {
    let first = lines.first()?;
    let first_text = first.text();
    let (mut title, mut used, separator) = match heading_kind(&first_text) {
        Some(HeadingKind::KeywordOnly) => {
            let numeral = lines
                .get(1)
                .map(Line::text)
                .filter(|text| is_numeral(text))?;
            (format!("{first_text} {numeral}"), 2, ": ")
        }
        Some(HeadingKind::Labelled) => (first_text, 1, ": "),
        Some(HeadingKind::Numeral) => {
            // A page number that leaked into the body is not a chapter.
            let bare = first_text.trim_end_matches(['.', ':']);
            if label.is_some_and(|label| label.eq_ignore_ascii_case(bare)) {
                return None;
            }
            (first_text, 1, ". ")
        }
        None => {
            let next = lines.get(1)?;
            return (after_paragraph_end
                && is_title_line(first, typical)
                && !starts_lowercase(next.first()))
            .then_some((first_text, 1));
        }
    };
    if let Some(sub) = lines.get(used) {
        let sub_text = sub.text();
        if is_title_line(sub, typical) && heading_kind(&sub_text).is_none() {
            title = format!(
                "{}{separator}{sub_text}",
                title.trim_end_matches(['.', ':'])
            );
            used += 1;
        }
    }
    Some((title, used))
}

fn heading_kind(text: &str) -> Option<HeadingKind> {
    if text.chars().count() > MAX_HEADING_CHARS {
        return None;
    }
    if is_numeral(text) {
        return Some(HeadingKind::Numeral);
    }
    let words: Vec<&str> = text.split(' ').collect();
    let keyword = words[0].trim_end_matches(['.', ':']).to_lowercase();
    if NUMBERED_KEYWORDS.contains(&keyword.as_str()) {
        if words.len() == 1 {
            return Some(HeadingKind::KeywordOnly);
        }
        let number_words = if is_numeral(words[1]) {
            1
        } else if words.len() >= 3 && is_numeral(&format!("{} {}", words[1], words[2])) {
            2
        } else {
            return None;
        };
        let rest = words[1 + number_words..].join(" ");
        let rest = rest.trim_start_matches(['-', '—', '–', ':', '.', ' ']);
        return (rest.is_empty() || is_title_case(rest)).then_some(HeadingKind::Labelled);
    }
    (STANDALONE_KEYWORDS.contains(&keyword.as_str())
        && words.len() <= MAX_HEADING_WORDS
        && (words.len() == 1 || is_title_case(&words[1..].join(" ")))
        && !text.ends_with(['.', ',', ';', '!', '?']))
    .then_some(HeadingKind::Labelled)
}

/// "3", "3.", "III", "xiv", "Three", "Twenty-One".
fn is_numeral(text: &str) -> bool {
    let bare = text.trim_end_matches(['.', ':']);
    if bare.is_empty() {
        return false;
    }
    if bare.chars().all(|c| c.is_ascii_digit()) {
        return bare
            .parse::<u32>()
            .is_ok_and(|value| (1..=300).contains(&value));
    }
    let lower = bare.to_lowercase();
    let roman_case =
        bare.chars().all(|c| "IVXLCDM".contains(c)) || bare.chars().all(|c| "ivxlcdm".contains(c));
    if roman_case && (1..=300).any(|value| bocr_ocr_models::to_roman(value) == lower) {
        return true;
    }
    let parts: Vec<&str> = lower
        .split([' ', '-'])
        .filter(|part| !part.is_empty())
        .collect();
    match parts.as_slice() {
        [one] => ONES.contains(one) || TENS.contains(one),
        [tens, one] => TENS.contains(tens) && ONES[..9].contains(one),
        _ => false,
    }
}

/// A short, unpunctuated, Title-Case line (a chapter title).
fn is_title_line(line: &Line, typical: usize) -> bool {
    #[allow(clippy::cast_precision_loss)] // line lengths are small
    let short = (line.chars as f32) < 0.7 * typical as f32;
    short
        && line.chars <= MAX_HEADING_CHARS
        && line.words.len() <= MAX_HEADING_WORDS
        && !line.first().starts_with(OPENERS)
        && is_title_case(&line.text())
}

fn is_title_case(text: &str) -> bool {
    if text.ends_with(['.', ',', ';', ':', '!', '?', '-', '—', '–']) || text.ends_with(CLOSERS)
    {
        return false;
    }
    let mut has_letters = false;
    for (index, word) in text.split(' ').enumerate() {
        let core = word.trim_matches(|c: char| !c.is_alphanumeric());
        let Some(first) = core.chars().next() else {
            continue;
        };
        if first.is_lowercase()
            && (index == 0 || !SMALL_WORDS.contains(&core.to_lowercase().as_str()))
        {
            return false;
        }
        has_letters |= core.chars().any(char::is_alphabetic);
    }
    has_letters
}

/// Joins a paragraph's lines into words, dehyphenating across line ends.
fn join_lines(lines: Vec<Line>) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    for line in lines {
        let mut rest = line.words.into_iter();
        let joined = match (words.last(), rest.as_slice().first()) {
            (Some(previous), Some(next)) => {
                join_across_break(&previous.text, &next.text).map(|text| (text, next.confidence))
            }
            _ => None,
        };
        if let (Some((text, confidence)), Some(previous)) = (joined, words.last_mut()) {
            previous.text = text;
            previous.confidence = f32::midpoint(previous.confidence, confidence);
            rest.next();
        }
        words.extend(rest);
    }
    words
}

/// Joins `left` (ending a line) and `right` (starting the next) into one
/// word when the line break split a word.
fn join_across_break(left: &str, right: &str) -> Option<String> {
    let last = left.chars().next_back()?;
    let stem = &left[..left.len() - last.len_utf8()];
    let stem_last = stem.chars().next_back()?;
    let right_first = right.chars().next()?;
    match last {
        '\u{AD}' => Some(format!("{stem}{right}")),
        '-' | '‐' | '‑' | '–' | '¬' => {
            if stem_last.is_alphabetic() && right_first.is_alphabetic() {
                Some(if keep_hyphen(stem, right) {
                    format!("{stem}-{right}")
                } else {
                    format!("{stem}{right}")
                })
            } else if stem_last.is_alphanumeric() && right_first.is_alphanumeric() {
                // "1914-" "1918": a range; keep the dash.
                Some(format!("{left}{right}"))
            } else {
                None
            }
        }
        // Em dashes are set closed in most books: "said—" "and" -> "said—and".
        '—' if stem_last.is_alphanumeric() || stem_last.is_ascii_punctuation() => {
            (right_first.is_alphanumeric() || right.starts_with(OPENERS))
                .then(|| format!("{left}{right}"))
        }
        _ => None,
    }
}

/// Whether a word hyphenated at a line end is a true compound.
fn keep_hyphen(stem: &str, right: &str) -> bool {
    if stem.contains(['-', '‐', '‑']) {
        // "mother-in-" "law": already a compound.
        return true;
    }
    let left_core = stem.trim_start_matches(|c: char| !c.is_alphanumeric());
    let right_core: String = right
        .chars()
        .take_while(|c| c.is_alphabetic() || *c == '\'' || *c == '’')
        .collect();
    if right_core.chars().next().is_some_and(char::is_uppercase) {
        // "Anglo-" "Saxon".
        return true;
    }
    if bocr_lexicon::is_word(&format!("{left_core}{right_core}")) {
        return false;
    }
    bocr_lexicon::is_word(left_core) && bocr_lexicon::is_word(&right_core)
}

/// Splits a paragraph's words into sentences.
fn segment(words: &[Word]) -> Vec<Sentence> {
    let mut text = String::new();
    let mut starts = Vec::with_capacity(words.len());
    for (index, word) in words.iter().enumerate() {
        if index > 0 {
            text.push(' ');
        }
        starts.push(text.len());
        text.push_str(&word.text);
    }
    let mut boundaries = vec![0];
    for (byte, _) in text.split_sentence_bound_indices() {
        let Ok(index) = starts.binary_search(&byte) else {
            continue;
        };
        if index > 0 && is_sentence_boundary(&words[index - 1].text, &words[index].text) {
            boundaries.push(index);
        }
    }
    boundaries.push(words.len());
    boundaries
        .windows(2)
        .filter(|pair| pair[0] < pair[1])
        .map(|pair| {
            let part = &words[pair[0]..pair[1]];
            #[allow(clippy::cast_precision_loss)] // word counts are small
            let confidence =
                part.iter().map(|word| word.confidence).sum::<f32>() / part.len() as f32;
            Sentence {
                anchor: TextAnchor {
                    page: part[0].page,
                    offset: part[0].offset,
                },
                text: part
                    .iter()
                    .map(|word| word.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" "),
                confidence,
            }
        })
        .collect()
}

/// Filters a UAX #29 sentence boundary between `previous` and `next`.
fn is_sentence_boundary(previous: &str, next: &str) -> bool {
    if starts_lowercase(next) {
        // `"Stop!" he cried.`, `It was 5 p.m. when`.
        return false;
    }
    let bare = previous.trim_start_matches(OPENERS);
    let lower = bare.to_lowercase();
    if ABBREVIATIONS.contains(&lower.as_str()) {
        return false;
    }
    let mut chars = bare.chars();
    if let (Some(initial), Some('.'), None) = (chars.next(), chars.next(), chars.next())
        && initial.is_uppercase()
    {
        // Initials: "J. R. R. Tolkien".
        return false;
    }
    !(NUMBER_ABBREVIATIONS.contains(&lower.as_str())
        && next
            .trim_start_matches(OPENERS)
            .starts_with(|c: char| c.is_ascii_digit()))
}
