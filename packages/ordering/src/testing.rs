//! Synthetic books, scan simulation and ground-truth evaluation for tests
//! (feature `testing`).
//!
//! * [`generate_book`] writes an English-like book: roman-numbered front
//!   matter (first page unnumbered), chapters whose openers carry no page
//!   number and a short top block, sentences and hyphenated words spanning
//!   page breaks, chapters ending at paragraph ends, optional blank pages
//!   before chapters, alternating running headers.
//! * [`simulate_scan`] sweeps the book the way a user would: single pages or
//!   two-page spreads (left even, right odd, same still), with skips,
//!   backtracking, repeated shots, OCR noise (character substitutions,
//!   dropped/occluded lines, low-confidence lines), misread page numbers
//!   (single-digit confusions such as 158 → 188) and junk captures.
//! * [`evaluate`] compares a solved book with the ground truth.
//!
//! Everything is driven by a seeded `SplitMix64` generator: same seed, same
//! book and scan.

use std::collections::{BTreeMap, BTreeSet};

use bocr_ocr_models::{
    BBox, HorizontalPosition, MarginPosition, NumeralStyle, OcrLine, OcrWord, PageLabel,
    PrintedPageNumber, QualityGrade,
};
use bocr_ordering_models::{Observation, ObservationId, OrderedBook, Slot, SpreadSide};

use crate::labels::confusions;

/// Deterministic `SplitMix64` random generator.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Generator seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x5851_f42d_4c95_7f2d)
    }

    /// Next 64 random bits.
    pub const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        crate::text::mix64(self.0)
    }

    /// Uniform in `0..n` (`n > 0`).
    #[allow(clippy::cast_possible_truncation)] // Result is below `n`.
    pub const fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Uniform in `[0, 1)`.
    #[allow(clippy::cast_precision_loss)] // 53 bits fit an f64 mantissa.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// True with probability `p`.
    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    /// Uniform in `[lo, hi)`.
    #[allow(clippy::cast_possible_truncation)] // f32 precision is enough.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        (hi - lo).mul_add(self.unit() as f32, lo)
    }

    /// A random element of `items` (non-empty).
    pub const fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

/// Everyday words (all in the bocr lexicon).
const WORDS: &[&str] = &[
    "the", "the", "the", "a", "a", "and", "and", "of", "of", "to", "to", "in", "was", "he", "she",
    "it", "that", "his", "her", "with", "for", "on", "at", "as", "they", "but", "had", "from",
    "by", "not", "old", "new", "long", "little", "great", "small", "dark", "cold", "quiet",
    "bright", "harbor", "boat", "sea", "wind", "light", "house", "door", "window", "road", "town",
    "river", "morning", "evening", "night", "day", "year", "hand", "face", "voice", "letter",
    "street", "garden", "field", "stone", "bridge", "rain", "fog", "storm", "captain", "keeper",
    "woman", "man", "child", "friend", "brother", "sister", "mother", "father", "walked", "looked",
    "turned", "said", "knew", "thought", "heard", "saw", "found", "left", "came", "went", "kept",
    "held", "watched", "waited", "spoke", "answered", "followed", "opened", "closed", "slowly",
    "quickly", "again", "never", "always", "still", "almost", "only", "once", "there", "here",
    "then", "now", "toward", "under", "over", "between", "behind", "beyond", "across", "without",
    "against", "every", "nothing", "someone", "another", "himself", "herself", "lamp", "shore",
    "island", "ship", "rope", "deck", "wave", "tide", "salt", "bread", "fire", "table", "chair",
    "book", "clock",
];

/// Long words that may be hyphenated across lines and pages.
const LONG_WORDS: &[&str] = &[
    "remarkable",
    "conversation",
    "understanding",
    "everything",
    "particular",
    "afternoon",
    "beautiful",
    "experience",
    "important",
    "together",
    "something",
    "different",
    "community",
    "certainly",
    "lighthouse",
    "remembered",
    "fisherman",
    "neighbours",
    "yesterday",
    "suddenly",
    "darkness",
    "whispered",
    "travelers",
    "mountains",
    "carefully",
];

const LINE_WIDTH: usize = 60;
const PAGE_LINES: usize = 26;
const OPENER_LINES: usize = 14;
const BOOK_TITLE: &str = "THE SILENT HARBOR";

/// Shape of a synthetic book.
#[derive(Clone, Debug)]
pub struct BookSpec {
    /// Roman-numbered front matter pages (rounded up to even, may be 0).
    pub roman_pages: u32,
    /// Arabic-numbered pages.
    pub arabic_pages: u32,
    /// Number of chapters (≥ 1).
    pub chapters: u32,
    /// Probability that the page before a chapter opener is blank.
    pub blank_before_chapter: f64,
}

impl Default for BookSpec {
    fn default() -> Self {
        Self {
            roman_pages: 6,
            arabic_pages: 60,
            chapters: 5,
            blank_before_chapter: 0.3,
        }
    }
}

/// One physical page of a synthetic book.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TruePage {
    /// The page's number in the book's numbering (printed or not).
    pub label: PageLabel,
    /// Whether the number is printed on the page.
    pub printed: bool,
    /// Running header.
    pub header: Option<String>,
    /// Body lines.
    pub lines: Vec<String>,
    /// Paragraph index per line.
    pub paragraphs: Vec<u32>,
    /// Blank page (never captured).
    pub blank: bool,
    /// First page of a chapter (or of the front matter).
    pub opener: bool,
}

impl TruePage {
    /// Whether the page is a verso (left, even) page.
    #[must_use]
    pub const fn is_left(&self) -> bool {
        !self.label.is_recto()
    }
}

/// A synthetic book in physical page order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Book {
    /// Pages in physical order.
    pub pages: Vec<TruePage>,
}

enum Token {
    Word(String),
    Paragraph,
}

struct Prose<'a> {
    rng: &'a mut Rng,
    pending: Option<String>,
    words_left: usize,
    sentences_left: usize,
    sentence_start: bool,
}

impl Prose<'_> {
    fn next(&mut self) -> Token {
        if let Some(word) = self.pending.take() {
            return Token::Word(word);
        }
        if self.words_left == 0 {
            if self.sentences_left == 0 {
                self.sentences_left = 2 + self.rng.below(5);
                self.words_left = 6 + self.rng.below(12);
                return Token::Paragraph;
            }
            self.sentences_left -= 1;
            self.words_left = 6 + self.rng.below(12);
        }
        let mut word = if self.rng.chance(0.08) {
            (*self.rng.pick(LONG_WORDS)).to_owned()
        } else {
            (*self.rng.pick(WORDS)).to_owned()
        };
        if self.sentence_start {
            let mut chars = word.chars();
            word = chars
                .next()
                .map(|c| c.to_uppercase().chain(chars).collect())
                .unwrap_or_default();
        }
        self.words_left -= 1;
        self.sentence_start = self.words_left == 0;
        if self.words_left == 0 {
            word.push(if self.rng.chance(0.1) { '?' } else { '.' });
        } else if self.rng.chance(0.07) {
            word.push(',');
        }
        Token::Word(word)
    }

    /// Ends the current sentence and paragraph.
    const fn finish(&mut self) {
        self.words_left = 0;
        self.sentences_left = 0;
        self.sentence_start = true;
    }
}

/// Lays out one page of prose. On the chapter's last page, stops at the first
/// paragraph end after `min_lines` lines.
fn layout(
    prose: &mut Prose<'_>,
    first: Option<String>,
    max_lines: usize,
    last: bool,
) -> (Vec<String>, Vec<u32>) {
    let mut lines = Vec::new();
    let mut paragraphs = Vec::new();
    let mut paragraph = 0_u32;
    if let Some(title) = first {
        lines.push(title);
        paragraphs.push(paragraph);
        paragraph += 1;
    }
    let mut line = String::new();
    loop {
        if lines.len() >= max_lines {
            break;
        }
        if last && lines.len() + 1 >= max_lines && prose.words_left > 0 {
            // Force the chapter to end on this page.
            prose.finish();
            if !line.is_empty() {
                if !line.ends_with(['.', '?']) {
                    let trimmed = line.trim_end_matches([',', '-']).len();
                    line.truncate(trimmed);
                    line.push('.');
                }
                lines.push(std::mem::take(&mut line));
                paragraphs.push(paragraph);
            }
            break;
        }
        match prose.next() {
            Token::Paragraph => {
                if !line.is_empty() {
                    lines.push(std::mem::take(&mut line));
                    paragraphs.push(paragraph);
                }
                paragraph += 1;
                if last && lines.len() >= 8 {
                    break;
                }
            }
            Token::Word(word) => {
                let needed = if line.is_empty() {
                    word.len()
                } else {
                    line.len() + 1 + word.len()
                };
                if needed <= LINE_WIDTH {
                    if !line.is_empty() {
                        line.push(' ');
                    }
                    line.push_str(&word);
                    continue;
                }
                let letters = word.chars().all(char::is_alphabetic);
                let room = LINE_WIDTH.saturating_sub(line.len() + 2);
                if letters && word.len() >= 8 && room >= 4 && prose.rng.chance(0.6) {
                    let split = (3 + prose.rng.below(word.len() - 5)).min(room);
                    if split >= 3 && word.len() - split >= 3 {
                        line.push(' ');
                        line.push_str(&word[..split]);
                        line.push('-');
                        prose.pending = Some(word[split..].to_owned());
                        lines.push(std::mem::take(&mut line));
                        paragraphs.push(paragraph);
                        continue;
                    }
                }
                lines.push(std::mem::take(&mut line));
                paragraphs.push(paragraph);
                line = word;
            }
        }
    }
    if !line.is_empty() {
        // The line did not fit on this page: carry its words over.
        // (`pending` is always empty here: it is consumed before `line` grows.)
        prose.pending = Some(line);
    }
    (lines, paragraphs)
}

/// Generates a synthetic book from `spec` and `seed`.
#[must_use]
#[allow(clippy::too_many_lines)] // One linear recipe; splitting obscures it.
pub fn generate_book(spec: &BookSpec, seed: u64) -> Book {
    let mut rng = Rng::new(seed);
    let roman = spec.roman_pages + spec.roman_pages % 2;
    let arabic = spec.arabic_pages.max(2);

    // Chapter starts (arabic values); chapter 1 starts at page 1.
    let mut starts = BTreeSet::from([1_u32]);
    let chapters = spec.chapters.clamp(1, (arabic / 3).max(1));
    let mut attempts = 0;
    while u32::try_from(starts.len()).unwrap_or(u32::MAX) < chapters && attempts < 1000 {
        attempts += 1;
        let start = 4 + u32::try_from(
            rng.below(
                usize::try_from(arabic.saturating_sub(5))
                    .unwrap_or(1)
                    .max(1),
            ),
        )
        .unwrap_or(0);
        if start < arabic && starts.iter().all(|s| s.abs_diff(start) >= 3) {
            starts.insert(start);
        }
    }
    let mut blanks = BTreeSet::new();
    for &start in starts.iter().skip(1) {
        if rng.chance(spec.blank_before_chapter)
            && !starts.contains(&(start - 1))
            && !starts.contains(&(start - 2))
        {
            blanks.insert(start - 1);
        }
    }
    let roman_blank = roman >= 4 && rng.chance(0.5);

    // Physical page list: (label, chapter key, opener, blank).
    let mut layout_pages: Vec<(PageLabel, u32, bool, bool)> = Vec::new();
    for value in 1..=roman {
        let blank = roman_blank && value == roman;
        layout_pages.push((PageLabel::roman(value), 0, value == 1, blank));
    }
    let mut chapter = 0;
    for value in 1..=arabic {
        if starts.contains(&value) {
            chapter += 1;
        }
        layout_pages.push((
            PageLabel::arabic(value),
            chapter,
            starts.contains(&value),
            blanks.contains(&value),
        ));
    }

    let mut pages = Vec::with_capacity(layout_pages.len());
    let mut prose = Prose {
        rng: &mut rng,
        pending: None,
        words_left: 0,
        sentences_left: 0,
        sentence_start: true,
    };
    let chapter_titles: Vec<String> = (0..=chapter)
        .map(|c| {
            if c == 0 {
                "PREFACE".to_owned()
            } else {
                format!("CHAPTER {}", bocr_ocr_models::to_roman(c).to_uppercase())
            }
        })
        .collect();
    for (index, &(label, chapter, opener, blank)) in layout_pages.iter().enumerate() {
        if blank {
            pages.push(TruePage {
                label,
                printed: false,
                header: None,
                lines: Vec::new(),
                paragraphs: Vec::new(),
                blank: true,
                opener: false,
            });
            continue;
        }
        if opener {
            prose.finish();
            prose.pending = None;
        }
        let last = layout_pages.get(index + 1).is_none_or(
            |&(_, next_chapter, next_opener, next_blank)| {
                next_chapter != chapter || next_opener || next_blank
            },
        );
        let title = opener.then(|| {
            if chapter == 0 {
                "Preface".to_owned()
            } else {
                format!("Chapter {chapter}")
            }
        });
        let max_lines = if opener { OPENER_LINES } else { PAGE_LINES };
        let (lines, paragraphs) = layout(&mut prose, title, max_lines, last);
        if last {
            prose.pending = None;
        }
        let header = (!opener).then(|| {
            if label.is_recto() || chapter == 0 {
                chapter_titles[usize::try_from(chapter).unwrap_or(0)].clone()
            } else {
                BOOK_TITLE.to_owned()
            }
        });
        pages.push(TruePage {
            label,
            printed: !opener,
            header,
            lines,
            paragraphs,
            blank: false,
            opener,
        });
    }
    Book { pages }
}

/// How the user sweeps the book.
#[derive(Clone, Debug)]
pub struct ScanSpec {
    /// Capture two-page spreads (otherwise single pages).
    pub spreads: bool,
    /// Probability of skipping a page/spread.
    pub skip: f64,
    /// Probability of going back 1-3 pages/spreads after a capture.
    pub backtrack: f64,
    /// Probability of capturing the same page/spread again right away.
    pub repeat: f64,
    /// OCR word-error scale (≈ fraction of corrupted words for a poor shot).
    pub noise: f64,
    /// Probability of occluding a block of lines (2 lines up to a third of
    /// the page; plus 10% of it as the per-line drop probability).
    pub drop_lines: f64,
    /// Probability that a page number is misread as a digit confusion.
    pub misread: f64,
    /// Probability of a junk capture per step.
    pub junk: f64,
    /// Probability that a spread capture yields only one of its pages.
    pub one_side: f64,
    /// Probability that a page is captured as 2-3 partial shots that only
    /// together cover it (see [`Crop`]): top + bottom crops, three
    /// overlapping horizontal bands, left + right crops (every line cut), or
    /// a corner occluded by a thumb plus a crop showing that corner. `1.0`:
    /// no page is ever captured whole. `0.0` leaves the random stream (and
    /// so the scan) exactly as without partial shots.
    pub partial: f64,
    /// Probability that a page is captured as 2-3 shots with a hand resting
    /// on it, moved between shots so that together they show every word
    /// (see [`Hand`] and [`hand_layouts`]). Hand shots carry
    /// `page_size`, `occluded` and cut flags; checked after `partial`.
    /// `0.0` leaves the random stream exactly as without hand shots.
    pub hands: f64,
}

impl Default for ScanSpec {
    fn default() -> Self {
        Self {
            spreads: true,
            skip: 0.08,
            backtrack: 0.08,
            repeat: 0.25,
            noise: 0.04,
            drop_lines: 0.1,
            misread: 0.05,
            junk: 0.0,
            one_side: 0.05,
            partial: 0.0,
            hands: 0.0,
        }
    }
}

/// A simulated scan with its ground truth.
#[derive(Clone, Debug, Default)]
pub struct Scan {
    /// Observations in capture order.
    pub observations: Vec<Observation>,
    /// Physical page index of each observation (`None` = junk).
    pub truth: BTreeMap<ObservationId, Option<usize>>,
    /// Observations whose printed number was misread.
    pub misread: BTreeSet<ObservationId>,
}

const CONFUSABLE: &[(char, char)] = &[
    ('e', 'c'),
    ('l', '1'),
    ('o', '0'),
    ('a', 'o'),
    ('h', 'b'),
    ('i', 'l'),
    ('n', 'h'),
    ('t', 'f'),
    ('s', '5'),
    ('r', 'n'),
];

fn corrupt(rng: &mut Rng, word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    if chars.is_empty() {
        return word.to_owned();
    }
    let position = rng.below(chars.len());
    let original = chars[position].to_ascii_lowercase();
    let replacement = CONFUSABLE
        .iter()
        .find(|(from, _)| *from == original)
        .map_or_else(
            || char::from(b'a' + u8::try_from(rng.below(26)).unwrap_or(0)),
            |(_, to)| *to,
        );
    chars
        .iter()
        .enumerate()
        .map(|(i, c)| if i == position { replacement } else { *c })
        .collect()
}

fn ocr_line(words: Vec<(String, f32)>, confidence: f32, paragraph: u32, row: i32) -> OcrLine {
    let top = 100 + row * 40;
    OcrLine {
        words: words
            .into_iter()
            .enumerate()
            .map(|(i, (text, confidence))| {
                let left = 80 + i32::try_from(i).unwrap_or(0) * 90;
                OcrWord {
                    text,
                    confidence,
                    bbox: BBox {
                        left,
                        top,
                        right: left + 80,
                        bottom: top + 30,
                    },
                }
            })
            .collect(),
        confidence,
        bbox: BBox {
            left: 80,
            top,
            right: 1200,
            bottom: top + 30,
        },
        paragraph,
        block: 0,
        layout_suspect: false,
        cut_end: false,
        cut_start: false,
    }
}

/// A rectangle hidden by a thumb: rows `top..bottom`, character columns
/// `left..right`.
#[derive(Clone, Copy, Debug)]
pub struct Corner {
    /// First hidden row.
    pub top: usize,
    /// Row after the last hidden row.
    pub bottom: usize,
    /// First hidden column.
    pub left: usize,
    /// Column after the last hidden column (`usize::MAX`: to the edge).
    pub right: usize,
}

/// What a partial shot shows of a page.
///
/// Rows `top..bottom` and character columns `left..right` of every line
/// (words straddling a cut become fragments or vanish), minus an occluded
/// `corner`. The page number (in the footer, outer corner) is visible only
/// when the crop includes it.
#[derive(Clone, Copy, Debug)]
pub struct Crop {
    /// First visible row.
    pub top: usize,
    /// Row after the last visible row.
    pub bottom: usize,
    /// First visible column.
    pub left: usize,
    /// Column after the last visible column (`usize::MAX`: uncut).
    pub right: usize,
    /// Occluded corner, if any.
    pub corner: Option<Corner>,
}

impl Crop {
    /// The whole page of `lines` lines.
    #[must_use]
    pub const fn whole(lines: usize) -> Self {
        Self {
            top: 0,
            bottom: lines,
            left: 0,
            right: usize::MAX,
            corner: None,
        }
    }

    /// Whether columns `start..end` of `row` are under the thumb.
    #[must_use]
    pub fn occludes(&self, row: usize, start: usize, end: usize) -> bool {
        self.corner
            .is_some_and(|c| row >= c.top && row < c.bottom && start < c.right && end > c.left)
    }

    /// Whether the printed page number of `page` (footer, outer side) is in
    /// view.
    #[must_use]
    pub fn shows_number(&self, page: &TruePage) -> bool {
        let lines = page.lines.len();
        let left = page.is_left();
        let side_visible = if left {
            self.left == 0
        } else {
            self.right == usize::MAX
        };
        let thumb = self.corner.is_some_and(|c| {
            c.bottom >= lines
                && if left {
                    c.left == 0
                } else {
                    c.right == usize::MAX
                }
        });
        self.bottom >= lines && side_visible && !thumb
    }
}

struct Simulator<'a> {
    book: &'a Book,
    spec: &'a ScanSpec,
    rng: Rng,
    scan: Scan,
    seq: u64,
    still: i64,
}

impl Simulator<'_> {
    fn grade(quality: f32) -> QualityGrade {
        if quality < 0.55 {
            QualityGrade::Poor
        } else if quality < 0.75 {
            QualityGrade::Acceptable
        } else {
            QualityGrade::Good
        }
    }

    fn push(&mut self, mut observation: Observation, truth: Option<usize>) {
        observation.id = 1000 + i64::try_from(self.seq).unwrap_or(0) * 3;
        observation.seq = self.seq;
        observation.still_id = self.still;
        self.seq += 1;
        self.scan.truth.insert(observation.id, truth);
        self.scan.observations.push(observation);
    }

    fn capture_page(&mut self, physical: usize, side: SpreadSide) {
        self.shoot(physical, side, None);
    }

    /// One noisy word: corrupted (low confidence) with probability `error`.
    fn noisy_word(&mut self, word: &str, error: f64, bad: &mut u8) -> (String, f32) {
        noisy(&mut self.rng, word, error, bad)
    }

    /// Visible words of line `row` (`text`) through `crop`, with noise. Words
    /// straddling a cut become fragments (low confidence) or vanish.
    fn cropped_words(
        &mut self,
        text: &str,
        row: usize,
        crop: &Crop,
        error: f64,
        bad: &mut u8,
    ) -> Vec<(String, f32)> {
        let mut out = Vec::new();
        let mut column = 0;
        for word in text.split(' ') {
            let (start, end) = (column, column + word.len());
            column = end + 1;
            if crop.occludes(row, start, end) {
                continue;
            }
            if start >= crop.left && end <= crop.right {
                out.push(self.noisy_word(word, error, bad));
                continue;
            }
            // Straddles a cut: a fragment of the visible part, sometimes.
            let visible = if start < crop.left && end > crop.left {
                word.get(crop.left - start..)
            } else if start < crop.right && end > crop.right {
                word.get(..crop.right - start)
            } else {
                None
            };
            if let Some(fragment) = visible.filter(|f| f.len() >= 2)
                && self.rng.chance(0.6)
            {
                *bad = bad.saturating_add(1);
                out.push((fragment.to_owned(), self.rng.range(25.0, 50.0)));
            }
        }
        out
    }

    /// Captures `physical` whole (`crop = None`, with the scan's random
    /// occlusion) or through `crop`.
    #[allow(clippy::too_many_lines)] // One linear recipe; splitting obscures it.
    fn shoot(&mut self, physical: usize, side: SpreadSide, crop: Option<&Crop>) {
        let book = self.book;
        let page = &book.pages[physical];
        let quality = if crop.is_some() {
            self.rng.range(0.4, 0.8)
        } else {
            self.rng.range(0.45, 1.0)
        };
        let error = self.spec.noise * f64::from(1.2 - quality);
        let mut rows: Vec<(usize, &String)> = page.lines.iter().enumerate().collect();
        if let Some(crop) = crop {
            rows.retain(|(row, _)| *row >= crop.top && *row < crop.bottom);
        } else if self.rng.chance(self.spec.drop_lines) && rows.len() >= 6 {
            // Occlude up to a third of the page at the top or bottom.
            let block = 2 + self.rng.below(rows.len() / 3 - 1);
            if self.rng.chance(0.5) {
                rows.drain(..block);
            } else {
                rows.truncate(rows.len() - block);
            }
        }
        let drop_each = self.spec.drop_lines * 0.1;
        rows.retain(|_| !self.rng.chance(drop_each));
        let mut body = Vec::with_capacity(rows.len());
        for (row, text) in rows {
            let mut bad = 0_u8;
            let mut words: Vec<(String, f32)> = match crop {
                None => text
                    .split(' ')
                    .map(|word| self.noisy_word(word, error, &mut bad))
                    .collect(),
                Some(crop) => self.cropped_words(text, row, crop, error, &mut bad),
            };
            if words.is_empty() {
                continue;
            }
            let read = (15.0_f32.mul_add(-f32::from(bad), 40.0_f32.mul_add(quality, 55.0))
                + self.rng.range(-5.0, 5.0))
            .clamp(5.0, 99.0);
            // A line cut through by a vertical crop edge reads badly.
            let cut = crop.is_some_and(|crop| {
                (row == crop.top && crop.top > 0)
                    || (row + 1 == crop.bottom && crop.bottom < page.lines.len())
            }) && self.rng.chance(0.6);
            if cut {
                for word in &mut words {
                    if self.rng.chance(0.5) {
                        word.0 = corrupt(&mut self.rng, &word.0);
                        word.1 = self.rng.range(15.0, 40.0);
                    }
                }
            }
            let confidence = if cut {
                self.rng.range(20.0, 45.0)
            } else {
                read
            };
            body.push(ocr_line(
                words,
                confidence,
                page.paragraphs[row],
                i32::try_from(row).unwrap_or(0),
            ));
        }
        let mut misread = false;
        let number_visible = crop.is_none_or(|crop| crop.shows_number(page));
        let printed_number = (page.printed && number_visible && self.rng.chance(0.93)).then(|| {
            let mut label = page.label;
            let mut confidence = self.rng.range(0.7, 0.99);
            if label.style == NumeralStyle::Arabic && self.rng.chance(self.spec.misread) {
                let alternatives = confusions(label.value);
                if !alternatives.is_empty() {
                    label.value = *self.rng.pick(&alternatives);
                    confidence = self.rng.range(0.4, 0.75);
                    misread = true;
                }
            }
            PrintedPageNumber {
                label,
                raw: label.to_string(),
                confidence,
                position: MarginPosition::Footer,
                horizontal: if page.is_left() {
                    HorizontalPosition::Left
                } else {
                    HorizontalPosition::Right
                },
            }
        });
        let header_visible = crop.is_none_or(|crop| crop.top == 0);
        let header_text = page
            .header
            .as_ref()
            .filter(|_| header_visible)
            .map(|header| {
                if self.rng.chance(error * 3.0) {
                    corrupt(&mut self.rng, header)
                } else {
                    header.clone()
                }
            });
        let observation = Observation {
            id: 0,
            seq: 0,
            session_id: 1,
            still_id: 0,
            side,
            printed_number,
            header_text,
            body,
            quality_score: quality,
            grade: Self::grade(quality),
            occluded: Vec::new(),
            page_size: (0, 0),
            pipeline_version: 0,
        };
        let id = 1000 + i64::try_from(self.seq).unwrap_or(0) * 3;
        if misread {
            self.scan.misread.insert(id);
        }
        self.push(observation, Some(physical));
    }

    /// Captures `physical` as 2-3 partial shots that together cover it (each
    /// its own still), in random order. Pages under 6 lines are shot whole.
    fn capture_partial(&mut self, physical: usize, side: SpreadSide) {
        let lines = self.book.pages[physical].lines.len();
        if lines < 6 {
            self.capture_page(physical, side);
            return;
        }
        let mut crops = self.partial_crops(lines);
        if self.rng.chance(0.5) {
            crops.reverse();
        }
        for crop in &crops {
            self.still += 1;
            self.shoot(physical, side, Some(crop));
        }
        self.still += 1;
    }

    /// 2-3 crops of a page of `lines` lines (≥ 6) that together cover it.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )] // Small non-negative line and column counts.
    fn partial_crops(&mut self, lines: usize) -> Vec<Crop> {
        let whole = Crop::whole(lines);
        let fraction = |rng: &mut Rng, lo: f32, hi: f32, of: usize| {
            (rng.range(lo, hi) * of as f32).round() as usize
        };
        match self.rng.below(4) {
            0 => {
                // Top part, then bottom part, overlapping by a few lines.
                let top_end = fraction(&mut self.rng, 0.5, 0.7, lines).clamp(3, lines - 1);
                let overlap = fraction(&mut self.rng, 0.1, 0.25, lines).max(3);
                vec![
                    Crop {
                        bottom: top_end,
                        ..whole
                    },
                    Crop {
                        top: top_end.saturating_sub(overlap),
                        ..whole
                    },
                ]
            }
            1 => {
                // Three bands overlapping by three lines.
                let third = lines / 3;
                vec![
                    Crop {
                        bottom: third + 3,
                        ..whole
                    },
                    Crop {
                        top: third,
                        bottom: 2 * third + 3,
                        ..whole
                    },
                    Crop {
                        top: 2 * third,
                        ..whole
                    },
                ]
            }
            2 => {
                // Left part and right part of every line (each 68-82% of
                // the width, so their middles overlap by ≥ 36%: ~3-4 words).
                let keep_left = fraction(&mut self.rng, 0.68, 0.82, LINE_WIDTH);
                let keep_right = fraction(&mut self.rng, 0.68, 0.82, LINE_WIDTH);
                vec![
                    Crop {
                        right: keep_left,
                        ..whole
                    },
                    Crop {
                        left: LINE_WIDTH - keep_right,
                        ..whole
                    },
                ]
            }
            _ => {
                // A thumb over a corner, plus a crop showing that corner.
                let height = (4 + self.rng.below(4)).min(lines / 2);
                let width = fraction(&mut self.rng, 0.3, 0.45, LINE_WIDTH);
                let at_top = self.rng.chance(0.5);
                let on_left = self.rng.chance(0.5);
                let (top, bottom) = if at_top {
                    (0, height)
                } else {
                    (lines - height, lines)
                };
                let (left, right) = if on_left {
                    (0, width)
                } else {
                    (LINE_WIDTH - width, usize::MAX)
                };
                let half = lines / 2 + 2;
                let cover = if at_top {
                    Crop {
                        bottom: half,
                        ..whole
                    }
                } else {
                    Crop {
                        top: lines - half,
                        ..whole
                    }
                };
                vec![
                    Crop {
                        corner: Some(Corner {
                            top,
                            bottom,
                            left,
                            right,
                        }),
                        ..whole
                    },
                    cover,
                ]
            }
        }
    }

    /// Captures `physical` as 2-3 shots with a hand on the page (one of
    /// [`hand_layouts`]), each its own still. Pages under 6 lines are shot
    /// whole.
    fn capture_hands(&mut self, physical: usize, side: SpreadSide) {
        let lines = self.book.pages[physical].lines.len();
        if lines < 6 {
            self.capture_page(physical, side);
            return;
        }
        let layouts = hand_layouts(lines);
        let layout = layouts[self.rng.below(layouts.len())].clone();
        for hand in layout {
            self.still += 1;
            let quality = self.rng.range(0.6, 0.95);
            let error = self.spec.noise * f64::from(1.2 - quality);
            let framing = Framing {
                dx: self.rng.range(-60.0, 60.0),
                dy: self.rng.range(-60.0, 60.0),
                scale: self.rng.range(0.85, 1.15),
            };
            let page = &self.book.pages[physical];
            let mut observation = hand_shot(page, &hand, framing, Some((&mut self.rng, error)));
            observation.side = side;
            observation.quality_score = quality;
            observation.grade = Self::grade(quality);
            observation.session_id = 1;
            self.push(observation, Some(physical));
        }
        self.still += 1;
    }

    fn capture_junk(&mut self) {
        let quality = self.rng.range(0.2, 0.45);
        let body = (0..5)
            .map(|row| {
                let words = (0..8)
                    .map(|_| {
                        let len = 3 + self.rng.below(6);
                        let word: String = (0..len)
                            .map(|_| {
                                char::from(b'a' + u8::try_from(self.rng.below(26)).unwrap_or(0))
                            })
                            .collect();
                        (word, self.rng.range(10.0, 50.0))
                    })
                    .collect();
                ocr_line(words, self.rng.range(10.0, 40.0), 0, row)
            })
            .collect();
        self.still += 1;
        self.push(
            Observation {
                id: 0,
                seq: 0,
                session_id: 1,
                still_id: 0,
                side: SpreadSide::Single,
                printed_number: None,
                header_text: None,
                body,
                quality_score: quality,
                grade: QualityGrade::Poor,
                occluded: Vec::new(),
                page_size: (0, 0),
                pipeline_version: 0,
            },
            None,
        );
    }

    fn capture_unit(&mut self, unit: &[usize]) {
        self.still += 1;
        let capturable: Vec<usize> = unit
            .iter()
            .copied()
            .filter(|p| !self.book.pages[*p].blank)
            .collect();
        let chosen: Vec<usize> =
            if self.spec.spreads && capturable.len() == 2 && self.rng.chance(self.spec.one_side) {
                vec![capturable[self.rng.below(2)]]
            } else {
                capturable
            };
        for physical in chosen {
            let side = if self.spec.spreads {
                if self.book.pages[physical].is_left() {
                    SpreadSide::Left
                } else {
                    SpreadSide::Right
                }
            } else {
                SpreadSide::Single
            };
            if self.spec.partial > 0.0 && self.rng.chance(self.spec.partial) {
                self.capture_partial(physical, side);
            } else if self.spec.hands > 0.0 && self.rng.chance(self.spec.hands) {
                self.capture_hands(physical, side);
            } else {
                self.capture_page(physical, side);
            }
        }
    }
}

/// Simulates a user sweeping `book` according to `spec`.
#[must_use]
pub fn simulate_scan(book: &Book, spec: &ScanSpec, seed: u64) -> Scan {
    let mut units: Vec<Vec<usize>> = Vec::new();
    if spec.spreads {
        let mut physical = 0;
        while physical < book.pages.len() {
            if book.pages[physical].is_left() && physical + 1 < book.pages.len() {
                units.push(vec![physical, physical + 1]);
                physical += 2;
            } else {
                units.push(vec![physical]);
                physical += 1;
            }
        }
    } else {
        units.extend((0..book.pages.len()).map(|p| vec![p]));
    }
    let mut sim = Simulator {
        book,
        spec,
        rng: Rng::new(seed),
        scan: Scan::default(),
        seq: 0,
        still: 0,
    };
    let mut position = 0;
    let mut steps = 0;
    while position < units.len() && steps < units.len() * 6 {
        steps += 1;
        if sim.rng.chance(spec.junk) {
            sim.capture_junk();
        }
        if sim.rng.chance(spec.skip) {
            position += 1;
            continue;
        }
        sim.capture_unit(&units[position]);
        if sim.rng.chance(spec.repeat) {
            sim.capture_unit(&units[position]);
        }
        if sim.rng.chance(spec.backtrack) {
            position = position.saturating_sub(1 + sim.rng.below(3));
        } else {
            position += 1;
        }
    }
    sim.scan
}

/// A clean (noise-free) shot of page `physical` through `crop`, as its own
/// still, for hand-built partial-capture scenarios.
///
/// Words straddling a cut are dropped; the printed number is read
/// (confidence 0.9) when the crop shows it, the header when it shows the
/// top.
#[must_use]
pub fn crop_page(
    book: &Book,
    physical: usize,
    crop: &Crop,
    id: ObservationId,
    seq: u64,
) -> Observation {
    let page = &book.pages[physical];
    let body = page
        .lines
        .iter()
        .enumerate()
        .filter(|(row, _)| *row >= crop.top && *row < crop.bottom)
        .filter_map(|(row, text)| {
            let mut column = 0;
            let words: Vec<(String, f32)> = text
                .split(' ')
                .filter_map(|word| {
                    let (start, end) = (column, column + word.len());
                    column = end + 1;
                    (start >= crop.left && end <= crop.right && !crop.occludes(row, start, end))
                        .then(|| (word.to_owned(), 90.0))
                })
                .collect();
            (!words.is_empty()).then(|| {
                ocr_line(
                    words,
                    90.0,
                    page.paragraphs[row],
                    i32::try_from(row).unwrap_or(0),
                )
            })
        })
        .collect();
    Observation {
        id,
        seq,
        session_id: 1,
        still_id: id,
        side: SpreadSide::Single,
        printed_number: (page.printed && crop.shows_number(page)).then(|| PrintedPageNumber {
            label: page.label,
            raw: page.label.to_string(),
            confidence: 0.9,
            position: MarginPosition::Footer,
            horizontal: if page.is_left() {
                HorizontalPosition::Left
            } else {
                HorizontalPosition::Right
            },
        }),
        header_text: page.header.clone().filter(|_| crop.top == 0),
        body,
        quality_score: 0.7,
        grade: QualityGrade::Acceptable,
        occluded: Vec::new(),
        page_size: (0, 0),
        pipeline_version: 0,
    }
}

/// A hand resting on the page, hiding rows `top..bottom` and character
/// columns `left..right` (`usize::MAX`: to the right edge).
///
/// Hands come in from a page edge: from a side (`left == 0` or `right ==
/// usize::MAX`; both: an arm across the page hides whole lines) or from the
/// bottom (`bottom` past the last line, fingers over the middle of lines).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hand {
    /// First hidden row.
    pub top: usize,
    /// Row after the last hidden row.
    pub bottom: usize,
    /// First hidden column.
    pub left: usize,
    /// Column after the last hidden column (`usize::MAX`: to the edge).
    pub right: usize,
}

impl Hand {
    /// Whether columns `start..end` of `row` are under the hand.
    #[must_use]
    pub const fn hides(&self, row: usize, start: usize, end: usize) -> bool {
        row >= self.top && row < self.bottom && start < self.right && end > self.left
    }
}

/// Pixel geometry of a simulated shot: page pixel `p` is at `p * scale +
/// (dx, dy)` in the shot's page image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Framing {
    /// Horizontal offset in pixels.
    pub dx: f32,
    /// Vertical offset in pixels.
    pub dy: f32,
    /// Scale.
    pub scale: f32,
}

impl Default for Framing {
    fn default() -> Self {
        Self {
            dx: 0.0,
            dy: 0.0,
            scale: 1.0,
        }
    }
}

/// Width of one character column in page pixels (hand shots).
pub const HAND_CHAR_WIDTH: i32 = 20;

/// Line pitch in page pixels (hand shots).
pub const HAND_LINE_PITCH: i32 = 40;

/// Left and top page margins in page pixels (hand shots).
pub const HAND_MARGIN: (i32, i32) = (80, 100);

/// Ways of shooting a page of `lines` lines (≥ 6) with a hand on it, one
/// [`Hand`] per shot, that together show every word.
///
/// One side then the other; the bottom then the top on one side; an arm
/// across the bottom lines (hiding them whole) then a hand on the top half;
/// three shots (top left, bottom right, an arm across the last lines);
/// fingers over the middle of the lower half (its lines read as two
/// parts) then a hand on the top half.
#[must_use]
pub fn hand_layouts(lines: usize) -> Vec<Vec<Hand>> {
    let half = lines / 2;
    let third = lines / 3;
    let quarter = (LINE_WIDTH * 2) / 5;
    let left = |top, bottom, width| Hand {
        top,
        bottom,
        left: 0,
        right: width,
    };
    let right = |top, bottom, width| Hand {
        top,
        bottom,
        left: LINE_WIDTH - width,
        right: usize::MAX,
    };
    let arm = |top, bottom| Hand {
        top,
        bottom,
        left: 0,
        right: usize::MAX,
    };
    vec![
        vec![left(third, lines, quarter), right(third, lines, quarter)],
        vec![left(half, lines, quarter), left(0, half, quarter)],
        vec![
            right(lines - third, lines, quarter + 6),
            right(0, third + 2, quarter),
        ],
        vec![arm(lines - 4, lines), left(0, half, quarter)],
        vec![
            left(0, half, quarter),
            right(half - 1, lines, quarter),
            arm(lines - 3, lines),
        ],
        // Fingers over the middle of the lower lines, then a hand on the
        // top half.
        vec![
            Hand {
                top: half,
                bottom: lines,
                left: LINE_WIDTH / 3,
                right: LINE_WIDTH * 2 / 3,
            },
            left(0, half, quarter),
        ],
    ]
}

/// A shot of `page` with `hand` on it, framed by `framing`.
///
/// Words under the hand are dropped (lines entirely under it are absent);
/// a line whose first (last) word is hidden is `cut_start` (`cut_end`); a
/// line the hand covers the middle of is read as two lines, its left part
/// (`cut_end`) then its right part (`cut_start`), as OCR reads them; the
/// hand's box is `occluded`; `page_size` is the framed page; word and line
/// boxes follow the words' character columns. With `noise = Some((rng,
/// error))` words are corrupted like [`simulate_scan`]'s (and a word
/// straddling the hand's edge sometimes shows as a low-confidence fragment);
/// without, every visible word is read at confidence 90. The printed number
/// is read when the hand leaves the footer's outer corner free, the header
/// when it leaves the top row free. Id, sequence number and still are 0.
#[must_use]
#[allow(clippy::too_many_lines)] // One linear recipe, like `Simulator::shoot`.
pub fn hand_shot(
    page: &TruePage,
    hand: &Hand,
    framing: Framing,
    mut noise: Option<(&mut Rng, f64)>,
) -> Observation {
    let to_pixel = |x: i32, y: i32| -> (i32, i32) {
        (
            framed(x, framing.scale, framing.dx),
            framed(y, framing.scale, framing.dy),
        )
    };
    let column_x =
        |column: usize| HAND_MARGIN.0 + i32::try_from(column).unwrap_or(0) * HAND_CHAR_WIDTH;
    let row_y = |row: usize| HAND_MARGIN.1 + i32::try_from(row).unwrap_or(0) * HAND_LINE_PITCH;
    let mut body = Vec::new();
    for (row, text) in page.lines.iter().enumerate() {
        // Visible runs of words, split where the hand hides words (OCR reads
        // the parts on either side of a hand as separate lines), with
        // whether hidden words precede and follow each run.
        let mut segments: Vec<(Vec<OcrWord>, bool, bool)> = Vec::new();
        let mut current: Vec<OcrWord> = Vec::new();
        let mut hidden_before = false;
        let mut column = 0;
        let mut bad = 0_u8;
        for word in text.split(' ') {
            let (start, end) = (column, column + word.len());
            column = end + 1;
            let place = |start: usize, end: usize| {
                let (left, top) = to_pixel(column_x(start), row_y(row));
                let (right, bottom) = to_pixel(column_x(end), row_y(row) + 30);
                BBox {
                    left,
                    top,
                    right,
                    bottom,
                }
            };
            if !hand.hides(row, start, end) {
                let read = match noise.as_mut() {
                    Some((rng, error)) => noisy(rng, word, *error, &mut bad),
                    None => (word.to_owned(), 90.0),
                };
                current.push(OcrWord {
                    text: read.0,
                    confidence: read.1,
                    bbox: place(start, end),
                });
                continue;
            }
            // A fragment of a word straddling the hand's edge, sometimes:
            // its visible start ends the run before the hand, its visible
            // end starts the run after it.
            let fragment = if start < hand.left {
                Some((&word[..hand.left - start], start, hand.left, true))
            } else if end > hand.right {
                Some((&word[hand.right - start..], hand.right, end, false))
            } else {
                None
            };
            let fragment = match (fragment, noise.as_mut()) {
                (Some((text, from, to, before)), Some((rng, _))) if text.len() >= 2 => {
                    rng.chance(0.3).then(|| {
                        bad = bad.saturating_add(1);
                        (
                            OcrWord {
                                text: text.to_owned(),
                                confidence: rng.range(25.0, 50.0),
                                bbox: place(from, to),
                            },
                            before,
                        )
                    })
                }
                _ => None,
            };
            if let Some((word, true)) = &fragment {
                current.push(word.clone());
            }
            if !current.is_empty() {
                segments.push((std::mem::take(&mut current), hidden_before, true));
            }
            hidden_before = true;
            if let Some((word, false)) = fragment {
                current.push(word);
            }
        }
        if !current.is_empty() {
            segments.push((current, hidden_before, false));
        }
        let confidence = match noise.as_mut() {
            Some((rng, _)) => {
                (15.0_f32.mul_add(-f32::from(bad), 88.0) + rng.range(-5.0, 5.0)).clamp(5.0, 99.0)
            }
            None => 90.0,
        };
        for (words, cut_start, cut_end) in segments {
            let bbox = BBox {
                left: words.iter().map(|w| w.bbox.left).min().unwrap_or(0),
                top: words.iter().map(|w| w.bbox.top).min().unwrap_or(0),
                right: words.iter().map(|w| w.bbox.right).max().unwrap_or(0),
                bottom: words.iter().map(|w| w.bbox.bottom).max().unwrap_or(0),
            };
            body.push(OcrLine {
                words,
                confidence,
                bbox,
                paragraph: page.paragraphs[row],
                block: 0,
                layout_suspect: false,
                cut_start,
                cut_end,
            });
        }
    }
    let lines = page.lines.len().max(PAGE_LINES);
    let page_right = 2 * HAND_MARGIN.0 + column_x(LINE_WIDTH) - HAND_MARGIN.0;
    let page_bottom = 2 * HAND_MARGIN.1 + row_y(lines) - HAND_MARGIN.1;
    let (width, height) = to_pixel(page_right, page_bottom);
    let (left, top) = to_pixel(
        if hand.left == 0 {
            0
        } else {
            column_x(hand.left)
        },
        if hand.top == 0 {
            0
        } else {
            row_y(hand.top) - 5
        },
    );
    let (right, bottom) = to_pixel(
        if hand.right == usize::MAX {
            page_right
        } else {
            column_x(hand.right)
        },
        if hand.bottom >= page.lines.len() {
            page_bottom
        } else {
            row_y(hand.bottom) - 5
        },
    );
    let occluded = vec![BBox {
        left: left.max(0),
        top: top.max(0),
        right: right.min(width),
        bottom: bottom.min(height),
    }];
    let outer_free = hand.bottom < page.lines.len()
        || if page.is_left() {
            hand.left > 0
        } else {
            hand.right != usize::MAX
        };
    Observation {
        id: 0,
        seq: 0,
        session_id: 1,
        still_id: 0,
        side: SpreadSide::Single,
        printed_number: (page.printed && outer_free).then(|| PrintedPageNumber {
            label: page.label,
            raw: page.label.to_string(),
            confidence: 0.9,
            position: MarginPosition::Footer,
            horizontal: if page.is_left() {
                HorizontalPosition::Left
            } else {
                HorizontalPosition::Right
            },
        }),
        header_text: page.header.clone().filter(|_| hand.top > 0),
        body,
        quality_score: 0.8,
        grade: QualityGrade::Good,
        occluded,
        page_size: (
            u32::try_from(width).unwrap_or(0),
            u32::try_from(height).unwrap_or(0),
        ),
        pipeline_version: 0,
    }
}

/// Page pixel `value` scaled and offset into a shot's image.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Small pixel values.
const fn framed(value: i32, scale: f32, offset: f32) -> i32 {
    (value as f32).mul_add(scale, offset).round() as i32
}

/// One noisy word: corrupted (low confidence) with probability `error`.
fn noisy(rng: &mut Rng, word: &str, error: f64, bad: &mut u8) -> (String, f32) {
    if rng.chance(error) {
        *bad = bad.saturating_add(1);
        (corrupt(rng, word), rng.range(20.0, 60.0))
    } else {
        (word.to_owned(), rng.range(70.0, 99.0))
    }
}

/// Drops some captures and adds exact re-shots of others (new id, still and
/// sequence number), as if the user had captured them again later.
/// Deterministic in `seed`.
pub fn perturb(scan: &mut Scan, seed: u64, drop: f64, duplicate: f64) {
    let mut rng = Rng::new(seed);
    let mut next_seq = scan.observations.iter().map(|o| o.seq).max().unwrap_or(0) + 1;
    let mut next_id = scan.observations.iter().map(|o| o.id).max().unwrap_or(0) + 1;
    let mut next_still = scan
        .observations
        .iter()
        .map(|o| o.still_id)
        .max()
        .unwrap_or(0)
        + 1;
    let mut kept = Vec::new();
    let mut extra = Vec::new();
    for obs in std::mem::take(&mut scan.observations) {
        if rng.chance(drop) {
            scan.truth.remove(&obs.id);
            continue;
        }
        if rng.chance(duplicate) {
            let mut copy = obs.clone();
            copy.id = next_id;
            copy.seq = next_seq;
            copy.still_id = next_still;
            next_id += 1;
            next_seq += 1;
            next_still += 1;
            scan.truth.insert(copy.id, scan.truth[&obs.id]);
            if scan.misread.contains(&obs.id) {
                scan.misread.insert(copy.id);
            }
            extra.push(copy);
        }
        kept.push(obs);
    }
    kept.extend(extra);
    scan.observations = kept;
}

/// Margin (summed read confidence) by which correct number reads must
/// outweigh misreads for a page's label to count as recoverable.
pub const CLEAR_MARGIN: f32 = 0.25;

/// Ground-truth comparison of a solved book.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Evaluation {
    /// Number of page slots.
    pub pages: usize,
    /// Distinct physical pages captured.
    pub captured: usize,
    /// Page slots mixing observations of different physical pages (or junk).
    pub impure: Vec<String>,
    /// Physical pages appearing in more than one slot (excluding pages with
    /// a misread number, counted in `misread_extra_pages`).
    pub split: Vec<usize>,
    /// Extra slots created by pages with a confidently misread number, whose
    /// shots the label veto keeps apart when their text differs too much.
    pub misread_extra_pages: usize,
    /// Captured physical pages missing from the output.
    pub lost: Vec<usize>,
    /// Adjacent printed pages (with a correct read) out of order.
    pub order_errors: Vec<String>,
    /// Uncaptured labels that should be reported missing but are not (checked
    /// in gaps whose captured pages all have a correct number read and that
    /// received no page from elsewhere).
    pub unreported_missing: Vec<PageLabel>,
    /// Labels reported missing that were captured with a correct read.
    pub false_missing: Vec<PageLabel>,
    /// Gaps between correctly read numbers whose numbers are not each
    /// accounted for exactly once (as a page label or a missing slot).
    pub gap_errors: Vec<String>,
    /// Captured pages whose output label differs from the truth.
    pub wrong_labels: usize,
    /// Captured pages without an output label.
    pub unlabeled: usize,
    /// Pages whose correct number reads do not clearly outweigh their
    /// misreads (by [`CLEAR_MARGIN`] summed confidence); their order and gaps
    /// are not asserted.
    pub uncorrectable: BTreeSet<usize>,
}

impl Evaluation {
    /// Whether identity and order are fully correct.
    #[must_use]
    pub const fn is_perfect(&self) -> bool {
        self.impure.is_empty()
            && self.split.is_empty()
            && self.lost.is_empty()
            && self.order_errors.is_empty()
            && self.unreported_missing.is_empty()
            && self.false_missing.is_empty()
            && self.gap_errors.is_empty()
    }
}

/// Compares `solved` with the truth of `book` and `scan`.
#[must_use]
#[allow(clippy::too_many_lines)] // One check per field of `Evaluation`, in order.
pub fn evaluate(book: &Book, scan: &Scan, solved: &OrderedBook) -> Evaluation {
    let mut eval = Evaluation::default();
    // Pages whose correct number reads outweigh their misreads (by summed
    // confidence) vs. pages dominated by misreads.
    let mut weights: BTreeMap<usize, (f32, f32)> = BTreeMap::new();
    let mut captured: BTreeSet<usize> = BTreeSet::new();
    for obs in &scan.observations {
        if let Some(Some(physical)) = scan.truth.get(&obs.id) {
            captured.insert(*physical);
            if let Some(number) = &obs.printed_number {
                let entry = weights.entry(*physical).or_default();
                if scan.misread.contains(&obs.id) {
                    entry.1 += number.confidence;
                } else {
                    entry.0 += number.confidence;
                }
            }
        }
    }
    let read_bad: BTreeSet<usize> = weights
        .iter()
        .filter(|(_, (_, bad))| *bad > 0.0)
        .map(|(p, _)| *p)
        .collect();
    let read_ok: BTreeSet<usize> = weights
        .iter()
        .filter(|(_, (ok, bad))| *bad == 0.0 || *ok > *bad + CLEAR_MARGIN)
        .map(|(p, _)| *p)
        .collect();
    eval.uncorrectable = weights
        .keys()
        .filter(|p| !read_ok.contains(p))
        .copied()
        .collect();
    eval.captured = captured.len();

    let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
    let mut sequence: Vec<usize> = Vec::new();
    for page in solved.pages() {
        eval.pages += 1;
        let truths: BTreeSet<Option<usize>> = page
            .members
            .iter()
            .map(|id| scan.truth.get(id).copied().flatten())
            .collect();
        if truths.len() > 1 {
            eval.impure
                .push(format!("page {} mixes {truths:?}", page.key));
            continue;
        }
        let Some(Some(physical)) = truths.into_iter().next() else {
            continue;
        };
        *seen.entry(physical).or_default() += 1;
        let truth = &book.pages[physical];
        match page.label {
            Some(label) if label == truth.label => {}
            Some(_) => eval.wrong_labels += 1,
            None => eval.unlabeled += 1,
        }
        // A vetoed misread shot forms its own slot at the misread number.
        let misread_copy = read_bad.contains(&physical) && page.label != Some(truth.label);
        if truth.printed && read_ok.contains(&physical) && !misread_copy {
            sequence.push(physical);
        }
    }
    // A confidently misread number vetoes merging with the page's other
    // shots unless their text is near-identical: such splits are expected.
    for (physical, count) in seen.iter().filter(|(_, count)| **count > 1) {
        if eval.uncorrectable.contains(physical) || read_bad.contains(physical) {
            eval.misread_extra_pages += count - 1;
        } else {
            eval.split.push(*physical);
        }
    }
    eval.lost = captured
        .iter()
        .filter(|p| !seen.contains_key(p))
        .copied()
        .collect();
    for pair in sequence.windows(2) {
        if pair[0] >= pair[1] {
            eval.order_errors.push(format!(
                "{} before {}",
                book.pages[pair[0]].label, book.pages[pair[1]].label
            ));
        }
    }

    let reported: BTreeSet<PageLabel> = solved
        .slots
        .iter()
        .filter_map(|slot| match slot {
            Slot::Missing { label, .. } => Some(*label),
            Slot::Page(_) => None,
        })
        .collect();
    // Labels at which uncorrectable misreads ended up distort their gaps.
    let distorted: Vec<PageLabel> = solved
        .pages()
        .filter(|page| {
            page.members.iter().any(|id| {
                scan.truth
                    .get(id)
                    .copied()
                    .flatten()
                    .is_some_and(|p| eval.uncorrectable.contains(&p))
            })
        })
        .filter_map(|page| page.label)
        .chain(eval.uncorrectable.iter().map(|p| book.pages[*p].label))
        .collect();
    let output_labels: Vec<(PageLabel, Option<usize>)> = solved
        .pages()
        .filter_map(|page| {
            let truths: BTreeSet<Option<usize>> = page
                .members
                .iter()
                .map(|id| scan.truth.get(id).copied().flatten())
                .collect();
            let truth = if truths.len() == 1 {
                truths.into_iter().next().flatten()
            } else {
                None
            };
            page.label.map(|label| (label, truth))
        })
        .collect();
    let anchors: Vec<PageLabel> = read_ok
        .iter()
        .filter(|p| book.pages[**p].printed)
        .map(|p| book.pages[*p].label)
        .collect();
    for window in anchors.windows(2) {
        let (a, b) = (window[0], window[1]);
        if a.style != b.style
            || b.value <= a.value + 1
            || distorted.iter().any(|label| *label > a && *label < b)
        {
            continue;
        }
        let inside: Vec<usize> = (0..book.pages.len())
            .filter(|p| {
                let label = book.pages[*p].label;
                label.style == a.style && label > a && label < b
            })
            .collect();
        // Consistency: every number in the gap is accounted for exactly once,
        // as a page label or as a missing slot.
        let in_gap = |label: &PageLabel| *label > a && *label < b;
        let missing_inside = reported.iter().filter(|l| in_gap(l)).count();
        let labeled_inside: Vec<&(PageLabel, Option<usize>)> = output_labels
            .iter()
            .filter(|(label, _)| in_gap(label))
            .collect();
        let distinct: BTreeSet<PageLabel> = reported
            .iter()
            .copied()
            .filter(|l| in_gap(l))
            .chain(labeled_inside.iter().map(|(label, _)| *label))
            .collect();
        if missing_inside + labeled_inside.len() != inside.len() || distinct.len() != inside.len() {
            eval.gap_errors.push(format!(
                "gap {a}..{b}: {missing_inside} missing + {} labeled pages != {}",
                labeled_inside.len(),
                inside.len()
            ));
        }
        // Exactness: unless a captured page in the gap has no correct number
        // read (its position is a guess) or the solver placed a page from
        // elsewhere into the gap, every uncaptured number must be missing.
        let unread = inside
            .iter()
            .any(|p| captured.contains(p) && !read_ok.contains(p));
        let intruder = labeled_inside
            .iter()
            .any(|(_, truth)| truth.is_none_or(|p| !inside.contains(&p)));
        if !unread && !intruder {
            for p in inside {
                let label = book.pages[p].label;
                if !captured.contains(&p) && !reported.contains(&label) {
                    eval.unreported_missing.push(label);
                }
            }
        }
    }
    for p in &read_ok {
        if reported.contains(&book.pages[*p].label) {
            eval.false_missing.push(book.pages[*p].label);
        }
    }
    eval
}

/// Edit similarity at or above which a fused line counts as a true line.
pub const LINE_FOUND_SIMILARITY: f32 = 0.9;

/// Text recovery of a solved book against the truth, over captured pages.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recall {
    /// True body lines of the captured pages.
    pub lines: usize,
    /// True lines found in their page's fused text (normalized edit
    /// similarity ≥ [`LINE_FOUND_SIMILARITY`]: whole lines, OCR noise
    /// tolerated).
    pub found: usize,
    /// Found lines in the true relative order (longest increasing run of
    /// their fused positions).
    pub ordered: usize,
    /// Fused lines matching no true line of their page (garbled, partial or
    /// foreign lines).
    pub spurious: usize,
    /// Pages with lines not found: `(label, missing true line indices)`.
    pub incomplete: Vec<(String, Vec<usize>)>,
}

impl Recall {
    /// `found / lines` (1 when there are no lines).
    #[must_use]
    pub fn found_ratio(&self) -> f64 {
        if self.lines == 0 {
            1.0
        } else {
            f64::from(u32::try_from(self.found).unwrap_or(u32::MAX))
                / f64::from(u32::try_from(self.lines).unwrap_or(u32::MAX))
        }
    }

    /// `ordered / lines` (1 when there are no lines).
    #[must_use]
    pub fn ordered_ratio(&self) -> f64 {
        if self.lines == 0 {
            1.0
        } else {
            f64::from(u32::try_from(self.ordered).unwrap_or(u32::MAX))
                / f64::from(u32::try_from(self.lines).unwrap_or(u32::MAX))
        }
    }
}

/// Length of the longest strictly increasing subsequence.
fn longest_increasing(values: &[usize]) -> usize {
    let mut tails: Vec<usize> = Vec::new();
    for &value in values {
        let at = tails.partition_point(|tail| *tail < value);
        if at == tails.len() {
            tails.push(value);
        } else {
            tails[at] = value;
        }
    }
    tails.len()
}

/// Line-level text recovery: for every captured physical page, its true
/// lines are looked up in the fused lines of the pure page slot that
/// recovers most of them.
#[must_use]
pub fn line_recall(book: &Book, scan: &Scan, solved: &OrderedBook) -> Recall {
    let mut recall = Recall::default();
    let mut best: BTreeMap<usize, (usize, usize, usize, Vec<usize>)> = BTreeMap::new();
    for page in solved.pages() {
        let truths: BTreeSet<Option<usize>> = page
            .members
            .iter()
            .map(|id| scan.truth.get(id).copied().flatten())
            .collect();
        let [Some(physical)] = truths.into_iter().collect::<Vec<_>>()[..] else {
            continue;
        };
        let fused: Vec<&str> = page.lines.iter().map(|l| l.text.as_str()).collect();
        let mut used = vec![false; fused.len()];
        let mut positions = Vec::new();
        let mut missing = Vec::new();
        for (index, truth) in book.pages[physical].lines.iter().enumerate() {
            let hit = fused
                .iter()
                .enumerate()
                .filter(|(j, line)| {
                    !used[*j] && line.len().abs_diff(truth.len()) * 6 <= truth.len().max(6)
                })
                .map(|(j, line)| (j, crate::text::edit_similarity(line, truth)))
                .filter(|(_, similarity)| *similarity >= LINE_FOUND_SIMILARITY)
                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
            if let Some((j, _)) = hit {
                used[j] = true;
                positions.push(j);
            } else {
                missing.push(index);
            }
        }
        let found = positions.len();
        let ordered = longest_increasing(&positions);
        let spurious = used.iter().filter(|u| !**u).count();
        let entry = best
            .entry(physical)
            .or_insert((0, 0, usize::MAX, Vec::new()));
        if entry.2 == usize::MAX || found > entry.0 {
            *entry = (found, ordered, spurious, missing);
        }
    }
    for (physical, (found, ordered, spurious, missing)) in best {
        recall.lines += book.pages[physical].lines.len();
        recall.found += found;
        recall.ordered += ordered;
        recall.spurious += spurious;
        if !missing.is_empty() {
            recall
                .incomplete
                .push((book.pages[physical].label.to_string(), missing));
        }
    }
    // Captured pages without any pure slot count as fully lost.
    let captured: BTreeSet<usize> = scan.truth.values().filter_map(|t| *t).collect();
    let solved_pages: BTreeSet<usize> = recall_pages(scan, solved);
    for physical in captured.difference(&solved_pages) {
        recall.lines += book.pages[*physical].lines.len();
        recall.incomplete.push((
            book.pages[*physical].label.to_string(),
            (0..book.pages[*physical].lines.len()).collect(),
        ));
    }
    recall
}

fn recall_pages(scan: &Scan, solved: &OrderedBook) -> BTreeSet<usize> {
    solved
        .pages()
        .filter_map(|page| {
            let truths: BTreeSet<Option<usize>> = page
                .members
                .iter()
                .map(|id| scan.truth.get(id).copied().flatten())
                .collect();
            match truths.into_iter().collect::<Vec<_>>()[..] {
                [Some(physical)] => Some(physical),
                _ => None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn book_words_are_dictionary_words() {
        for word in WORDS.iter().chain(LONG_WORDS) {
            assert!(bocr_lexicon::is_word(word), "{word}");
        }
    }

    #[test]
    fn book_shape() {
        let book = generate_book(&BookSpec::default(), 7);
        assert_eq!(book.pages.len(), 66);
        assert!(book.pages.iter().any(|p| p.opener && !p.printed));
        for page in book.pages.iter().filter(|p| !p.blank) {
            assert!(page.lines.len() >= 6, "{:?}", page.label);
            assert!(
                page.lines.iter().all(|l| l.len() <= LINE_WIDTH + 1),
                "{:?}",
                page.lines
            );
        }
        assert_eq!(generate_book(&BookSpec::default(), 7), book);
    }
}
