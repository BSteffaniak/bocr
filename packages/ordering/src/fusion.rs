//! Multi-shot line fusion.
//!
//! The base shot's lines are the skeleton. Every other shot (best quality
//! first) is aligned to the current fused lines by a maximum-weight common
//! subsequence over lines (line similarity = character-trigram Dice,
//! short-circuited by exact equality and clear word-level Dice; only pairs
//! with similarity ≥ [`LINE_MATCH`] may align). Gaps cost nothing anywhere,
//! so the alignment is overlap-aware: a top-of-page shot and a bottom-of-page
//! shot align on their shared lines at any vertical offset. The search is
//! banded around the offsets of textually identical lines (and the main
//! diagonal); without any identical line it covers the full matrix.
//!
//! Then, per aligned pair and per run of unaligned lines:
//!
//! * aligned pairs are merged at word level ([`MERGE_MIN_WORDS`] fuzzy word
//!   matches): every matched word keeps its more confident reading and the
//!   unmatched start and end of the line come from whichever line has more
//!   of them, so a left-cut and a right-cut reading of one line splice into
//!   the full line and a half line never replaces a full one. Lines that do
//!   not share enough words keep the more plausible reading;
//! * choices between readings prefer plausible text over raw recognizer
//!   confidence (ROVER-style): of two differing readings of one word, the one
//!   [`bocr_lexicon::assess_word`] finds clearly more plausible wins, then
//!   the one more shots agree on (votes), then the more confident one; of
//!   two whole lines, a non-suspect one wins over a suspect one, then the
//!   higher [`bocr_lexicon::assess_line`] score;
//! * lines of the other shot before the first aligned pair (prefix) or after
//!   the last one (suffix) extend the page at that end; runs inside are
//!   inserted where the fused text has no unaligned lines (e.g. occluded in
//!   the base). Inserted lines must not be mostly garbage
//!   ([`INSERT_MAX_BADNESS`]) or layout-suspect, and need confidence ≥
//!   [`INSERT_MIN_CONFIDENCE`],
//!   or ≥ [`INSERT_FLOOR_CONFIDENCE`] when mostly dictionary words (noisy
//!   but real text, not junk);
//! * unaligned runs on both sides are treated as badly read versions of the
//!   same lines and paired positionally: fully when of equal length, else
//!   (at the page's ends) from the side next to the aligned lines, the rest
//!   of the longer run extending the page;
//! * a shot sharing no line with the fused text yet is retried after the
//!   other shots (another shot may bridge it); one that never aligns is
//!   left out.

use std::borrow::Cow;
use std::cell::OnceCell;

use bocr_lexicon::LineAssessment;
use bocr_ocr_models::OcrWord;
use bocr_ordering_models::{FusedLine, Observation, ObservationId};

use crate::text::{dice, fuzzy_equal, fuzzy_key, mix64, ratio, token_hash, trigrams};

/// Minimum line similarity for two lines to align.
pub const LINE_MATCH: f32 = 0.5;

/// Minimum confidence (0-100) for inserting a line missing from the base.
pub const INSERT_MIN_CONFIDENCE: f32 = 60.0;

/// Minimum confidence (0-100) for inserting a line below
/// [`INSERT_MIN_CONFIDENCE`]; such lines must also be mostly dictionary
/// words.
pub const INSERT_FLOOR_CONFIDENCE: f32 = 25.0;

/// Lines more than this bad ([`bocr_lexicon::LineAssessment::badness`]) are
/// never inserted from another shot.
pub const INSERT_MAX_BADNESS: f32 = 0.35;

/// Minimum fuzzy word matches for merging two aligned lines word by word.
pub const MERGE_MIN_WORDS: usize = 2;

/// Lines within this many positions of an identical-line offset (or of the
/// main diagonal) are compared.
const OFFSET_BAND: usize = 4;

/// Identical-line offsets kept for banding (most frequent first).
const MAX_OFFSETS: usize = 6;

/// Minimum mean word confidence for an unmatched line start/end to win over
/// the other line's.
const EDGE_MIN_CONFIDENCE: f32 = 35.0;

/// Two readings of one word whose plausibility differs by more than this are
/// decided by plausibility alone.
pub const PLAUSIBILITY_MARGIN: f32 = 0.25;

/// One line of one shot or a merged line. Trigrams are computed only when two
/// lines are not textually identical.
struct Line<'a> {
    source: ObservationId,
    /// Index of the line in the source observation's body.
    index: usize,
    confidence: f32,
    words: Cow<'a, [OcrWord]>,
    /// Per word: how many shots read it this way, and the best competing
    /// reading (ROVER-style voting across shots). Empty: one vote each, no
    /// competing readings (a single shot's line).
    tallies: Vec<Tally>,
    /// Whether every reading the line came from had a layout problem.
    layout_suspect: bool,
    /// Normalized hash of each word (0: no letters or digits), followed by
    /// the non-zero ones sorted (one allocation; see `hashes`/`sorted`).
    hash_buffer: Vec<u64>,
    /// Hash of the normalized words in order.
    key: u64,
    grams: OnceCell<Vec<u32>>,
    assessment: OnceCell<LineAssessment>,
}

impl<'a> Line<'a> {
    fn new(
        source: ObservationId,
        index: usize,
        confidence: f32,
        words: Cow<'a, [OcrWord]>,
        tallies: Vec<Tally>,
        layout_suspect: bool,
    ) -> Self {
        let count = words.len();
        let mut hash_buffer: Vec<u64> = Vec::with_capacity(2 * count);
        hash_buffer.extend(words.iter().map(|word| token_hash(&word.text).unwrap_or(0)));
        let key = hash_buffer
            .iter()
            .filter(|hash| **hash != 0)
            .fold(0x2545_f491_4f6c_dd1d_u64, |acc, hash| {
                mix64(acc.rotate_left(17) ^ hash)
            });
        for index in 0..count {
            if hash_buffer[index] != 0 {
                hash_buffer.push(hash_buffer[index]);
            }
        }
        hash_buffer[count..].sort_unstable();
        Self {
            source,
            index,
            confidence,
            words,
            tallies,
            layout_suspect,
            hash_buffer,
            key,
            grams: OnceCell::new(),
            assessment: OnceCell::new(),
        }
    }

    fn of(observation: &'a Observation, index: usize) -> Self {
        let line = &observation.body[index];
        Self::new(
            observation.id,
            index,
            line.confidence,
            Cow::Borrowed(&line.words),
            Vec::new(),
            line.layout_suspect,
        )
    }

    /// Text plausibility of the line; suspect also when its layout is.
    fn assessment(&self) -> LineAssessment {
        *self.assessment.get_or_init(|| {
            let mut assessment = bocr_lexicon::assess_line(
                self.words
                    .iter()
                    .map(|word| (word.text.as_str(), word.confidence)),
            );
            assessment.suspect |= self.layout_suspect;
            assessment
        })
    }

    /// Normalized hash of each word (0: no letters or digits).
    fn hashes(&self) -> &[u64] {
        &self.hash_buffer[..self.words.len()]
    }

    /// The tally of word `index`.
    fn tally(&self, index: usize) -> &Tally {
        static SINGLE: Tally = Tally::single();
        self.tallies.get(index).unwrap_or(&SINGLE)
    }

    /// Appends the tallies of words `range` to `out`.
    fn extend_tallies(&self, out: &mut Vec<Tally>, range: std::ops::Range<usize>) {
        if self.tallies.is_empty() {
            out.extend(range.map(|_| Tally::single()));
        } else {
            out.extend_from_slice(&self.tallies[range]);
        }
    }

    /// Sorted non-zero word hashes.
    fn sorted(&self) -> &[u64] {
        &self.hash_buffer[self.words.len()..]
    }

    fn text(&self) -> String {
        self.words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn grams(&self) -> &[u32] {
        self.grams.get_or_init(|| trigrams(&self.text()))
    }

    /// Character-trigram Dice similarity, short-circuited by exact equality
    /// and by the (cheap) word-level Dice when that is clearly high or low.
    fn similarity(&self, other: &Self) -> f32 {
        if self.key == other.key {
            return 1.0;
        }
        let words = ratio(
            2 * intersection_multiset(self.sorted(), other.sorted()),
            self.sorted().len() + other.sorted().len(),
        );
        if words >= LINE_MATCH || words < 0.15 {
            words
        } else {
            dice(self.grams(), other.grams())
        }
    }

    /// Whether the line may be inserted from another shot: not mostly
    /// garbage (badness at most [`INSERT_MAX_BADNESS`]) nor layout-suspect (a
    /// mixed-up line would add text that is not on the page), and confident,
    /// or fairly confident and mostly dictionary words. A real line with a
    /// damaged word is inserted (and stays suspect): better than a gap.
    fn insertable(&self) -> bool {
        if self.layout_suspect || self.assessment().badness > INSERT_MAX_BADNESS {
            return false;
        }
        if self.confidence >= INSERT_MIN_CONFIDENCE {
            return true;
        }
        if self.confidence < INSERT_FLOOR_CONFIDENCE {
            return false;
        }
        let alphabetic: Vec<&str> = self
            .words
            .iter()
            .map(|word| word.text.as_str())
            .filter(|word| bocr_lexicon::is_alphabetic(word))
            .collect();
        let known = alphabetic
            .iter()
            .filter(|word| bocr_lexicon::is_word(word))
            .count();
        !alphabetic.is_empty() && known * 10 >= alphabetic.len() * 7
    }
}

/// Votes for one fused word: shots that read it as chosen, and the best
/// competing reading with its votes.
#[derive(Clone, Debug, Default)]
struct Tally {
    votes: u16,
    runner_up: Option<Box<(OcrWord, u16)>>,
}

impl Tally {
    const fn single() -> Self {
        Self {
            votes: 1,
            runner_up: None,
        }
    }
}

/// Size of the intersection of two sorted multisets.
fn intersection_multiset(a: &[u64], b: &[u64]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

/// Alignment step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Pair(usize, usize),
    OnlyBase(usize),
    OnlyOther(usize),
}

/// Offsets `i - j` of textually identical lines (most frequent first, at most
/// [`MAX_OFFSETS`]).
fn identical_offsets(base: &[Line<'_>], other: &[Line<'_>]) -> Vec<isize> {
    let mut keys: Vec<(u64, usize)> = base
        .iter()
        .enumerate()
        .filter(|(_, line)| !line.sorted().is_empty())
        .map(|(i, line)| (line.key, i))
        .collect();
    keys.sort_unstable();
    let mut counts: Vec<(isize, usize)> = Vec::new();
    for (j, line) in other.iter().enumerate() {
        if line.sorted().is_empty() {
            continue;
        }
        let start = keys.partition_point(|(key, _)| *key < line.key);
        for &(_, i) in keys[start..].iter().take_while(|(key, _)| *key == line.key) {
            let offset =
                isize::try_from(i).unwrap_or(isize::MAX) - isize::try_from(j).unwrap_or(isize::MAX);
            match counts.iter_mut().find(|(o, _)| *o == offset) {
                Some(entry) => entry.1 += 1,
                None => counts.push((offset, 1)),
            }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    counts.truncate(MAX_OFFSETS);
    counts.into_iter().map(|(offset, _)| offset).collect()
}

/// Maximum-weight common subsequence of lines (gaps are free, so leading and
/// trailing overhangs on either side cost nothing). Pairs are considered
/// near identical-line offsets and the main diagonal, or everywhere when no
/// line is identical.
fn align(base: &[Line<'_>], other: &[Line<'_>]) -> Vec<Step> {
    let (n, m) = (base.len(), other.len());
    // Fast path: same number of lines, each matching its counterpart.
    if n == m && (0..n).all(|i| base[i].similarity(&other[i]) >= LINE_MATCH) {
        return (0..n).map(|i| Step::Pair(i, i)).collect();
    }
    let offsets = identical_offsets(base, other);
    let band = isize::try_from(OFFSET_BAND).unwrap_or(isize::MAX);
    let near = |i: usize, j: usize| {
        let offset =
            isize::try_from(i).unwrap_or(isize::MAX) - isize::try_from(j).unwrap_or(isize::MAX);
        offsets.is_empty()
            || offset.abs() <= band
            || offsets.iter().any(|o| (offset - o).abs() <= band)
    };
    let width = m + 1;
    let mut score = vec![0.0_f32; (n + 1) * width];
    // Traceback direction per cell: 0 = pair, 1 = skip base line, 2 = skip
    // other line (ties prefer that order).
    let mut direction = vec![0_u8; (n + 1) * width];
    for i in 0..=n {
        for j in 0..=m {
            let cell = i * width + j;
            if i == 0 && j == 0 {
                continue;
            }
            let mut best = (f32::NEG_INFINITY, 0_u8);
            if i > 0 && j > 0 && near(i - 1, j - 1) {
                let similarity = base[i - 1].similarity(&other[j - 1]);
                if similarity >= LINE_MATCH {
                    best = (score[cell - width - 1] + similarity, 0);
                }
            }
            if i > 0 && score[cell - width] > best.0 {
                best = (score[cell - width], 1);
            }
            if j > 0 && score[cell - 1] > best.0 {
                best = (score[cell - 1], 2);
            }
            score[cell] = best.0;
            direction[cell] = best.1;
        }
    }
    let mut steps = Vec::with_capacity(n + m);
    let (mut i, mut j) = (n, m);
    while i > 0 || j > 0 {
        match direction[i * width + j] {
            0 => {
                steps.push(Step::Pair(i - 1, j - 1));
                i -= 1;
                j -= 1;
            }
            1 => {
                steps.push(Step::OnlyBase(i - 1));
                i -= 1;
            }
            _ => {
                steps.push(Step::OnlyOther(j - 1));
                j -= 1;
            }
        }
    }
    steps.reverse();
    steps
}

/// Exact and typo-tolerant keys of the words of `line`: `(hash, fuzzy)`,
/// hash 0 for words without letters or digits (never match), fuzzy key 0
/// unless the word is missing from `other` (only those need it).
fn word_keys(line: &Line<'_>, other: &Line<'_>) -> Vec<(u64, u64)> {
    line.words
        .iter()
        .zip(line.hashes())
        .map(|(word, &hash)| {
            let missing = hash != 0 && other.sorted().binary_search(&hash).is_err();
            (
                hash,
                if missing {
                    fuzzy_key(&word.text, hash)
                } else {
                    0
                },
            )
        })
        .collect()
}

/// Whether two word keys match: equal words, or (score 9 vs 10) the same
/// word with one substituted character (see [`fuzzy_equal`]).
const fn word_match(a: (u64, u64), b: (u64, u64)) -> u32 {
    if a.0 != 0 && a.0 == b.0 {
        10
    } else if a.1 != 0 && b.1 != 0 && fuzzy_equal(a.1, b.1) {
        9
    } else {
        0
    }
}

/// Matched word index pairs (ascending) of a fuzzy longest common
/// subsequence of two word lists (exact matches preferred).
fn word_pairs(first: &[(u64, u64)], second: &[(u64, u64)]) -> Vec<(usize, usize)> {
    let (rows, columns) = (first.len(), second.len());
    // Fast path: the same words, position by position (OCR noise only).
    if rows == columns
        && first
            .iter()
            .zip(second)
            .all(|(one, other)| word_match(*one, *other) > 0)
    {
        return (0..rows).map(|index| (index, index)).collect();
    }
    let width = columns + 1;
    let mut score = vec![0_u32; (rows + 1) * width];
    for i in 1..=rows {
        for j in 1..=columns {
            let cell = i * width + j;
            let matched = word_match(first[i - 1], second[j - 1]);
            let pair = if matched > 0 {
                score[cell - width - 1] + matched
            } else {
                0
            };
            score[cell] = pair.max(score[cell - width]).max(score[cell - 1]);
        }
    }
    // Traceback preferring a pair whenever it is optimal: of equally good
    // alignments, the one whose matches sit closest together (a repeated
    // word must not stretch the match block).
    let mut pairs = Vec::new();
    let (mut i, mut j) = (rows, columns);
    while i > 0 && j > 0 {
        let cell = i * width + j;
        let matched = word_match(first[i - 1], second[j - 1]);
        if matched > 0 && score[cell] == score[cell - width - 1] + matched {
            pairs.push((i - 1, j - 1));
            i -= 1;
            j -= 1;
        } else if score[cell] == score[cell - width] {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    pairs.reverse();
    pairs
}

fn mean_confidence(words: &[OcrWord]) -> f32 {
    if words.is_empty() {
        return 0.0;
    }
    words.iter().map(|word| word.confidence).sum::<f32>() / ratio(words.len(), 1)
}

/// Chooses between the unmatched starts (or ends) of two merged lines: the
/// one with more words (the other line was cut there), unless only the other
/// is confidently read; ties go to `a` when `prefer_a`. Returns whether `a`
/// won.
fn pick_edge(a: &[OcrWord], b: &[OcrWord], prefer_a: bool) -> bool {
    if a.is_empty() || b.is_empty() {
        return b.is_empty();
    }
    let (good_a, good_b) = (
        mean_confidence(a) >= EDGE_MIN_CONFIDENCE,
        mean_confidence(b) >= EDGE_MIN_CONFIDENCE,
    );
    if good_a != good_b {
        return good_a;
    }
    match a.len().cmp(&b.len()) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => prefer_a,
    }
}

/// A line being spliced from two readings `x` and `y`.
struct Builder {
    words: Vec<OcrWord>,
    tallies: Vec<Tally>,
    /// Words taken from `x` and from `y`.
    counts: (usize, usize),
    prefer_x: bool,
}

impl Builder {
    fn new(capacity: usize, prefer_x: bool) -> Self {
        Self {
            words: Vec::with_capacity(capacity),
            tallies: Vec::with_capacity(capacity),
            counts: (0, 0),
            prefer_x,
        }
    }

    const fn count(&mut self, is_x: bool, words: usize) {
        if is_x {
            self.counts.0 += words;
        } else {
            self.counts.1 += words;
        }
    }

    /// Takes words `range` of `line` as they are.
    fn take(&mut self, line: &Line<'_>, range: std::ops::Range<usize>, is_x: bool) {
        self.words.extend_from_slice(&line.words[range.clone()]);
        line.extend_tallies(&mut self.tallies, range.clone());
        self.count(is_x, range.len());
    }

    /// Votes on aligned word `p` of `x` and `q` of `y`.
    fn vote(&mut self, x: &Line<'_>, p: usize, y: &Line<'_>, q: usize) {
        let (word, tally, is_x) = vote(x, p, y, q, self.prefer_x);
        self.words.push(word);
        self.tallies.push(tally);
        self.count(is_x, 1);
    }

    /// Votes word by word over two equally long runs of unmatched words
    /// (`length` words from each start), as aligned readings of the same
    /// words.
    fn vote_run(&mut self, (x, p): (&Line<'_>, usize), (y, q): (&Line<'_>, usize), length: usize) {
        for offset in 0..length {
            self.vote(x, p + offset, y, q + offset);
        }
    }

    /// Fills the gap between two matched words: equally long gaps are voted
    /// word by word; a word missing on one side was more likely dropped than
    /// invented on the other; otherwise the clearly more plausible run wins.
    fn gap(
        &mut self,
        (x, gap_x): (&Line<'_>, std::ops::Range<usize>),
        (y, gap_y): (&Line<'_>, std::ops::Range<usize>),
    ) {
        if !gap_x.is_empty() && gap_x.len() == gap_y.len() {
            self.vote_run((x, gap_x.start), (y, gap_y.start), gap_x.len());
            return;
        }
        let use_x = if gap_x.is_empty() || gap_y.is_empty() {
            !gap_x.is_empty()
        } else {
            let (score_x, score_y) = (
                run_plausibility(&x.words[gap_x.clone()]),
                run_plausibility(&y.words[gap_y.clone()]),
            );
            if (score_x - score_y).abs() > PLAUSIBILITY_MARGIN {
                score_x > score_y
            } else {
                self.prefer_x
            }
        };
        if use_x {
            self.take(x, gap_x, true);
        } else {
            self.take(y, gap_y, false);
        }
    }

    /// Fills an unmatched start or end: voted word by word when equally
    /// long, else the side [`pick_edge`] chooses (the other line was cut).
    fn edge(
        &mut self,
        (x, edge_x): (&Line<'_>, std::ops::Range<usize>),
        (y, edge_y): (&Line<'_>, std::ops::Range<usize>),
    ) {
        if edge_x.len() == edge_y.len() {
            self.vote_run((x, edge_x.start), (y, edge_y.start), edge_x.len());
        } else if pick_edge(
            &x.words[edge_x.clone()],
            &y.words[edge_y.clone()],
            self.prefer_x,
        ) {
            self.take(x, edge_x, true);
        } else {
            self.take(y, edge_y, false);
        }
    }
}

/// Word-level merge of two aligned readings of one line, or `None` when they
/// share fewer than [`MERGE_MIN_WORDS`] words or the shared words are not
/// one dense block.
fn splice<'a>(x: &Line<'a>, y: &Line<'a>) -> Option<Line<'a>> {
    let pairs = word_pairs(&word_keys(x, y), &word_keys(y, x));
    let (&(p0, q0), &(p1, q1)) = (pairs.first()?, pairs.last()?);
    let span = (p1 - p0 + 1).max(q1 - q0 + 1);
    if pairs.len() < MERGE_MIN_WORDS || pairs.len() * 5 < span * 3 {
        return None;
    }
    let prefer_x = if x.layout_suspect == y.layout_suspect {
        x.confidence >= y.confidence
    } else {
        y.layout_suspect
    };
    let mut builder = Builder::new(x.words.len().max(y.words.len()) + 2, prefer_x);
    builder.edge((x, 0..p0), (y, 0..q0));
    for (k, &(p, q)) in pairs.iter().enumerate() {
        builder.vote(x, p, y, q);
        if let Some(&(next_p, next_q)) = pairs.get(k + 1) {
            builder.gap((x, p + 1..next_p), (y, q + 1..next_q));
        }
    }
    builder.edge((x, p1 + 1..x.words.len()), (y, q1 + 1..y.words.len()));
    let (from_x, from_y) = builder.counts;
    let (source, index) = if from_x >= from_y {
        (x.source, x.index)
    } else {
        (y.source, y.index)
    };
    Some(Line::new(
        source,
        index,
        x.confidence.max(y.confidence),
        Cow::Owned(builder.words),
        builder.tallies,
        x.layout_suspect && y.layout_suspect,
    ))
}

/// Mean word plausibility of a run of words.
fn run_plausibility(words: &[OcrWord]) -> f32 {
    if words.is_empty() {
        return 0.0;
    }
    words
        .iter()
        .map(|word| bocr_lexicon::assess_word(&word.text).score)
        .sum::<f32>()
        / ratio(words.len(), 1)
}

/// One distinct reading of a word during a vote.
struct Candidate {
    word: OcrWord,
    votes: u16,
    hash: u64,
    plausibility: f32,
    from_x: bool,
}

/// Whether reading `a` beats reading `b`: clearly more plausible (by more
/// than [`PLAUSIBILITY_MARGIN`]), else more votes, else more confident; full
/// ties keep `b` (the earlier candidate).
fn beats(a: &Candidate, b: &Candidate) -> bool {
    if (a.plausibility - b.plausibility).abs() > PLAUSIBILITY_MARGIN {
        return a.plausibility > b.plausibility;
    }
    match a.votes.cmp(&b.votes) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => a.word.confidence > b.word.confidence,
    }
}

/// Votes on two aligned readings of one word (each with its runner-up):
/// identical readings add up their votes, then the best reading wins (see
/// [`beats`]; ties prefer `x` when `prefer_x`). Returns the winning word,
/// its tally (with the best other reading as runner-up) and whether it is
/// `x`'s main reading.
fn vote(x: &Line<'_>, p: usize, y: &Line<'_>, q: usize, prefer_x: bool) -> (OcrWord, Tally, bool) {
    // Fast path: the same reading on both sides and no competing readings.
    let (tally_x, tally_y) = (x.tally(p), y.tally(q));
    if x.hashes()[p] != 0
        && x.hashes()[p] == y.hashes()[q]
        && tally_x.runner_up.is_none()
        && tally_y.runner_up.is_none()
    {
        let (word_x, word_y) = (&x.words[p], &y.words[q]);
        let take_x = match word_x.confidence.total_cmp(&word_y.confidence) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => prefer_x,
        };
        let tally = Tally {
            votes: tally_x.votes.saturating_add(tally_y.votes),
            runner_up: None,
        };
        return if take_x {
            (word_x.clone(), tally, true)
        } else {
            (word_y.clone(), tally, false)
        };
    }
    let mut candidates: Vec<Candidate> = Vec::with_capacity(4);
    let mut add = |word: &OcrWord, votes: u16, from_x: bool| {
        let hash = crate::text::token_hash(&word.text).unwrap_or(0);
        if let Some(existing) = candidates
            .iter_mut()
            .find(|candidate| hash != 0 && candidate.hash == hash)
        {
            existing.votes = existing.votes.saturating_add(votes);
            if word.confidence > existing.word.confidence {
                existing.word = word.clone();
                existing.from_x = from_x;
            }
            return;
        }
        candidates.push(Candidate {
            word: word.clone(),
            votes,
            hash,
            plausibility: bocr_lexicon::assess_word(&word.text).score,
            from_x,
        });
    };
    let (first, second) = if prefer_x {
        ((x, p, true), (y, q, false))
    } else {
        ((y, q, false), (x, p, true))
    };
    for (line, index, is_x) in [first, second] {
        add(&line.words[index], line.tally(index).votes, is_x);
    }
    for (line, index, _) in [first, second] {
        if let Some((word, votes)) = line.tally(index).runner_up.as_deref() {
            add(word, *votes, false);
        }
    }
    let mut best = 0;
    for index in 1..candidates.len() {
        if beats(&candidates[index], &candidates[best]) {
            best = index;
        }
    }
    let winner = candidates.swap_remove(best);
    let mut runner_up: Option<Candidate> = None;
    for candidate in candidates {
        if runner_up
            .as_ref()
            .is_none_or(|current| beats(&candidate, current))
        {
            runner_up = Some(candidate);
        }
    }
    let tally = Tally {
        votes: winner.votes,
        runner_up: runner_up.map(|candidate| Box::new((candidate.word, candidate.votes))),
    };
    (winner.word, tally, winner.from_x)
}

/// The better of two whole readings of one line: a non-suspect reading over
/// a suspect one, then the more plausible, then the more confident (ties keep
/// `current`). Identical readings add up their votes.
fn better<'a>(current: Line<'a>, candidate: Line<'a>) -> Line<'a> {
    let candidate_wins = if current.key == candidate.key {
        // Same words: only the layout flag and confidence can differ.
        match (current.layout_suspect, candidate.layout_suspect) {
            (true, false) => true,
            (false, true) => false,
            _ => candidate.confidence > current.confidence,
        }
    } else {
        let (a, b) = (current.assessment(), candidate.assessment());
        match (a.suspect, b.suspect) {
            (true, false) => true,
            (false, true) => false,
            _ if (b.score - a.score).abs() > f32::EPSILON => b.score > a.score,
            _ => candidate.confidence > current.confidence,
        }
    };
    let (mut winner, loser) = if candidate_wins {
        (candidate, current)
    } else {
        (current, candidate)
    };
    if winner.key == loser.key && winner.words.len() == loser.words.len() {
        let mut tallies = Vec::with_capacity(winner.words.len());
        winner.extend_tallies(&mut tallies, 0..winner.words.len());
        for (index, tally) in tallies.iter_mut().enumerate() {
            tally.votes = tally.votes.saturating_add(loser.tally(index).votes);
        }
        winner.tallies = tallies;
    }
    winner
}

/// Merges two readings of one line: word by word when they share words,
/// else the better one (see [`better`]). When exactly one reading has a
/// layout problem (holes, mixed rows) and the other is about as long (a
/// shorter one is a cut line and is spliced as usual), the other is kept
/// whole unless the splice is at least two words longer (complementary
/// left/right crops): words spliced from a mixed-up line (page curl joins
/// halves of two lines, all real words) would only spoil it.
fn merge_pair<'a>(current: Line<'a>, candidate: Line<'a>) -> Line<'a> {
    if current.key == candidate.key {
        return better(current, candidate);
    }
    if current.layout_suspect != candidate.layout_suspect {
        let (clean, broken) = if current.layout_suspect {
            (&candidate, &current)
        } else {
            (&current, &candidate)
        };
        if clean.words.len() + 1 >= broken.words.len() {
            let clean_words = clean.words.len();
            return match splice(&current, &candidate) {
                Some(spliced) if spliced.words.len() >= clean_words + 2 => spliced,
                _ => better(current, candidate),
            };
        }
    }
    splice(&current, &candidate).unwrap_or_else(|| better(current, candidate))
}

/// Where a run of unaligned lines sits relative to the aligned pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Run {
    /// Before the first aligned pair.
    Prefix,
    /// Between two aligned pairs.
    Interior,
    /// After the last aligned pair.
    Suffix,
}

/// Emits one run of unaligned lines (`base` from the fused text, `other`
/// from the shot being merged).
fn flush<'a>(out: &mut Vec<Line<'a>>, base: Vec<Line<'a>>, other: Vec<Line<'a>>, run: Run) {
    let insert = |out: &mut Vec<Line<'a>>, lines: Vec<Line<'a>>| {
        out.extend(lines.into_iter().filter(Line::insertable));
    };
    if other.is_empty() {
        out.extend(base);
    } else if base.is_empty() {
        insert(out, other);
    } else if base.len() == other.len() {
        out.extend(base.into_iter().zip(other).map(|(b, o)| merge_pair(b, o)));
    } else {
        let paired = base.len().min(other.len());
        match run {
            Run::Interior => out.extend(base),
            Run::Prefix => {
                let (mut base, mut other) = (base, other);
                let base_tail = base.split_off(base.len() - paired);
                let other_tail = other.split_off(other.len() - paired);
                out.extend(base);
                insert(out, other);
                out.extend(
                    base_tail
                        .into_iter()
                        .zip(other_tail)
                        .map(|(b, o)| merge_pair(b, o)),
                );
            }
            Run::Suffix => {
                let (mut base, mut other) = (base, other);
                let base_rest = base.split_off(paired);
                let other_rest = other.split_off(paired);
                out.extend(base.into_iter().zip(other).map(|(b, o)| merge_pair(b, o)));
                out.extend(base_rest);
                insert(out, other_rest);
            }
        }
    }
}

/// The merge of one shot into the fused lines, or both back when they share
/// no line (and neither is empty).
type Merged<'a> = Result<Vec<Line<'a>>, (Vec<Line<'a>>, Vec<Line<'a>>)>;

/// Merges `other` (one shot) into `fused`.
fn merge<'a>(fused: Vec<Line<'a>>, other: Vec<Line<'a>>) -> Merged<'a> {
    let steps = align(&fused, &other);
    if !fused.is_empty()
        && !other.is_empty()
        && !steps.iter().any(|step| matches!(step, Step::Pair(..)))
    {
        return Err((fused, other));
    }
    let mut base: Vec<Option<Line<'a>>> = fused.into_iter().map(Some).collect();
    let mut add: Vec<Option<Line<'a>>> = other.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(base.len() + add.len());
    let (mut only_base, mut only_other) = (Vec::new(), Vec::new());
    let mut run = Run::Prefix;
    for step in steps {
        match step {
            Step::Pair(i, j) => {
                flush(
                    &mut out,
                    std::mem::take(&mut only_base),
                    std::mem::take(&mut only_other),
                    run,
                );
                run = Run::Interior;
                if let (Some(current), Some(candidate)) = (base[i].take(), add[j].take()) {
                    out.push(merge_pair(current, candidate));
                }
            }
            Step::OnlyBase(i) => only_base.extend(base[i].take()),
            Step::OnlyOther(j) => only_other.extend(add[j].take()),
        }
    }
    let last = if run == Run::Prefix {
        Run::Interior
    } else {
        Run::Suffix
    };
    flush(&mut out, only_base, only_other, last);
    Ok(out)
}

fn lines_of(observation: &Observation) -> Vec<Line<'_>> {
    (0..observation.body.len())
        .map(|index| Line::of(observation, index))
        .collect()
}

/// Fuses the body lines of `members` (shots of one physical page) using
/// `base` as the skeleton.
///
/// Other shots are merged best quality first (ties: lowest id); a shot that
/// shares no line with the fused text yet is retried after the others.
/// Returns no lines when `base` is not a member.
#[must_use]
pub fn fuse(members: &[&Observation], base: ObservationId) -> Vec<FusedLine> {
    let Some(base_observation) = members.iter().find(|obs| obs.id == base) else {
        return Vec::new();
    };
    let mut others: Vec<&Observation> = members
        .iter()
        .copied()
        .filter(|obs| obs.id != base)
        .collect();
    others.sort_by(|a, b| {
        b.quality_score
            .total_cmp(&a.quality_score)
            .then(a.id.cmp(&b.id))
    });
    let mut fused = lines_of(base_observation);
    let mut pending: Vec<Vec<Line<'_>>> = others.into_iter().map(lines_of).collect();
    while !pending.is_empty() {
        let before = pending.len();
        let mut deferred = Vec::new();
        for other in pending {
            match merge(fused, other) {
                Ok(merged) => fused = merged,
                Err((unchanged, other)) => {
                    fused = unchanged;
                    deferred.push(other);
                }
            }
        }
        if deferred.len() == before {
            log::debug!(
                "ordering.fuse_unaligned base={base} shots={}",
                deferred.len()
            );
            break;
        }
        pending = deferred;
    }
    fused
        .into_iter()
        .map(|line| {
            let assessment = line.assessment();
            FusedLine {
                text: line.text(),
                confidence: line.confidence,
                source: line.source,
                source_line: u32::try_from(line.index).unwrap_or(u32::MAX),
                plausibility: assessment.score,
                suspect: assessment.suspect,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use bocr_ocr_models::{BBox, OcrLine, OcrWord, QualityGrade};
    use bocr_ordering_models::SpreadSide;

    use super::*;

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

    fn obs(id: i64, quality: f32, lines: &[(&str, f32)]) -> Observation {
        Observation {
            id,
            seq: u64::try_from(id).unwrap(),
            session_id: 1,
            still_id: id,
            side: SpreadSide::Single,
            printed_number: None,
            header_text: None,
            body: lines.iter().map(|(text, conf)| line(text, *conf)).collect(),
            quality_score: quality,
            grade: QualityGrade::Good,
            occluded: Vec::new(),
            page_size: (0, 0),
        }
    }

    #[test]
    fn picks_the_more_confident_line() {
        let a = obs(
            1,
            0.9,
            &[
                ("the harbor was quiet that morning", 90.0),
                ("and the boats lay still in thc fog", 50.0),
                ("nobody spoke of the storm again", 92.0),
            ],
        );
        let b = obs(
            2,
            0.6,
            &[
                ("the harbor was qu1et that morning", 60.0),
                ("and the boats lay still in the fog", 88.0),
                ("nobody spoke of the storm again", 70.0),
            ],
        );
        let fused = fuse(&[&a, &b], 1);
        let texts: Vec<_> = fused.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "the harbor was quiet that morning",
                "and the boats lay still in the fog",
                "nobody spoke of the storm again"
            ]
        );
        assert_eq!((fused[1].source, fused[1].source_line), (2, 1));
        assert_eq!((fused[0].source, fused[2].source), (1, 1));
    }

    #[test]
    fn inserts_lines_occluded_in_the_base() {
        let a = obs(
            1,
            0.9,
            &[
                ("first line of the page here", 90.0),
                ("third line closes it", 90.0),
            ],
        );
        let b = obs(
            2,
            0.5,
            &[
                ("first line of the page here", 80.0),
                ("second line was hidden by a thumb", 85.0),
                ("third line closes it", 80.0),
            ],
        );
        let fused = fuse(&[&a, &b], 1);
        assert_eq!(fused.len(), 3);
        assert_eq!(fused[1].text, "second line was hidden by a thumb");
        assert_eq!(fused[1].source, 2);
    }

    #[test]
    fn low_confidence_extra_lines_are_not_inserted() {
        let a = obs(1, 0.9, &[("alpha beta gamma delta", 90.0)]);
        let b = obs(
            2,
            0.5,
            &[("alpha beta gamma delta", 80.0), ("zzkq xxv qqq", 20.0)],
        );
        assert_eq!(fuse(&[&a, &b], 1).len(), 1);
    }

    /// Line `i` of a synthetic 40-line page: every token is a distinct
    /// compound of two dictionary words (plausible text, unique per position).
    fn page_line(i: usize) -> String {
        const WORDS: [&str; 41] = [
            "harbor", "keeper", "lantern", "window", "stone", "letter", "morning", "river",
            "garden", "captain", "bridge", "evening", "anchor", "basket", "candle", "dinner",
            "engine", "forest", "gravel", "hammer", "island", "jacket", "kettle", "ladder",
            "marble", "needle", "orchard", "pepper", "quarry", "ribbon", "saddle", "timber",
            "valley", "wagon", "yellow", "zipper", "beacon", "cellar", "meadow", "pillow",
            "tunnel",
        ];
        (0..10)
            .map(|k| {
                let n = i * 10 + k;
                format!("{}-{}", WORDS[n % 41], WORDS[(n / 41 + n * 7) % 41])
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn refs(lines: &[(String, f32)]) -> Vec<(&str, f32)> {
        lines.iter().map(|(t, c)| (t.as_str(), *c)).collect()
    }

    fn texts(fused: &[FusedLine]) -> Vec<String> {
        fused.iter().map(|line| line.text.clone()).collect()
    }

    #[test]
    fn overlapping_crops_align_at_any_offset() {
        let truth: Vec<String> = (0..35).map(page_line).collect();
        let top: Vec<(&str, f32)> = truth[..20].iter().map(|l| (l.as_str(), 85.0)).collect();
        let bottom: Vec<(&str, f32)> = truth[14..].iter().map(|l| (l.as_str(), 80.0)).collect();
        for (a, b) in [(&top, &bottom), (&bottom, &top)] {
            let first = obs(1, 0.9, a);
            let second = obs(2, 0.5, b);
            assert_eq!(texts(&fuse(&[&first, &second], 1)), truth);
        }
    }

    #[test]
    fn cut_edge_lines_and_noisy_extensions() {
        let mut truth: Vec<String> = (0..24).map(page_line).collect();
        truth[2] = "the keeper walked slowly along the stone wall toward home".to_owned();
        let noisy = "the kecper walked slowly along the stone wall toward home";
        // Top crop: its last line is cut through (garbled, low confidence)
        // and one line only it has is noisy but real text.
        let mut top: Vec<(String, f32)> = truth[..14].iter().map(|l| (l.clone(), 85.0)).collect();
        top[13] = ("hxrbor130 kecper1 lxntern132 w1ndow".to_owned(), 30.0);
        top[2] = (noisy.to_owned(), 45.0);
        // Bottom crop: its first line is cut through.
        let mut bottom: Vec<(String, f32)> =
            truth[10..].iter().map(|l| (l.clone(), 80.0)).collect();
        bottom[0] = ("st0ne10 1etter".to_owned(), 25.0);
        let first = obs(1, 0.5, &refs(&bottom));
        let second = obs(2, 0.4, &refs(&top));
        let fused = texts(&fuse(&[&first, &second], 1));
        let mut expected = truth.clone();
        expected[2] = noisy.to_owned();
        assert_eq!(fused, expected);
    }

    #[test]
    fn left_and_right_crops_splice_into_full_lines() {
        let truth: Vec<String> = (0..8).map(page_line).collect();
        let words = |line: &str| line.split(' ').map(str::to_owned).collect::<Vec<_>>();
        // Left crop: the first 7 words, the 8th cut to a fragment. Right
        // crop: from the 4th word, the 3rd cut to a fragment.
        let left: Vec<(String, f32)> = truth
            .iter()
            .map(|line| {
                let w = words(line);
                (format!("{} {}", w[..7].join(" "), &w[7][..3]), 70.0)
            })
            .collect();
        let right: Vec<(String, f32)> = truth
            .iter()
            .map(|line| {
                let w = words(line);
                (
                    format!("{} {}", &w[2][w[2].len() - 2..], w[3..].join(" ")),
                    75.0,
                )
            })
            .collect();
        let a = obs(1, 0.6, &refs(&left));
        let b = obs(2, 0.5, &refs(&right));
        assert_eq!(texts(&fuse(&[&a, &b], 1)), truth);
        assert_eq!(texts(&fuse(&[&a, &b], 2)), truth);
        // A half line never replaces the full line, whatever the confidence.
        let full: Vec<(&str, f32)> = truth.iter().map(|l| (l.as_str(), 60.0)).collect();
        let c = obs(3, 0.9, &full);
        assert_eq!(texts(&fuse(&[&c, &a], 3)), truth);
        assert_eq!(texts(&fuse(&[&a, &c], 1)), truth);
    }

    #[test]
    fn shots_without_shared_lines_wait_for_a_bridge() {
        let truth: Vec<String> = (0..30).map(page_line).collect();
        let lines = |range: std::ops::Range<usize>| -> Vec<(&str, f32)> {
            truth[range].iter().map(|l| (l.as_str(), 85.0)).collect()
        };
        let top = obs(1, 0.9, &lines(0..12));
        let bottom = obs(2, 0.8, &lines(18..30));
        let middle = obs(3, 0.4, &lines(10..20));
        assert_eq!(texts(&fuse(&[&top, &bottom, &middle], 1)), truth);
    }

    #[test]
    fn plausible_words_beat_confident_garble() {
        let a = obs(
            1,
            0.9,
            &[("the keeper walked tbe long way home to tlie harbor", 90.0)],
        );
        let b = obs(
            2,
            0.5,
            &[("the keeper walked the long way home to the harbor", 60.0)],
        );
        let fused = fuse(&[&a, &b], 1);
        assert_eq!(
            texts(&fused),
            ["the keeper walked the long way home to the harbor"]
        );
        assert!(!fused[0].suspect, "{fused:?}");
    }

    #[test]
    fn agreeing_shots_outvote_a_confident_one() {
        let base = obs(
            1,
            0.9,
            &[("the old card rolled slowly down the hill", 95.0)],
        );
        let second = obs(
            2,
            0.6,
            &[("the old cart rolled slowly down the hill", 70.0)],
        );
        let third = obs(
            3,
            0.5,
            &[("the old cart rolled slowly down the hill", 70.0)],
        );
        // Alone, the more confident reading wins; two shots agreeing beat it.
        assert_eq!(
            texts(&fuse(&[&base, &second], 1)),
            ["the old card rolled slowly down the hill"]
        );
        assert_eq!(
            texts(&fuse(&[&base, &second, &third], 1)),
            ["the old cart rolled slowly down the hill"]
        );
    }

    #[test]
    fn suspect_lines_are_reported_and_repaired() {
        let garbled = "tl1e rnorning carne s1owly ovcr tbe watcr aud";
        let clean = "the morning came slowly over the water and";
        let a = obs(
            1,
            0.9,
            &[(garbled, 70.0), ("nobody spoke of the storm", 90.0)],
        );
        let fused = fuse(&[&a], 1);
        assert!(fused[0].suspect && !fused[1].suspect, "{fused:?}");
        assert!(fused[0].plausibility < fused[1].plausibility);
        let b = obs(
            2,
            0.5,
            &[(clean, 65.0), ("nobody spoke of the storm", 85.0)],
        );
        let fused = fuse(&[&a, &b], 1);
        assert_eq!(texts(&fused), [clean, "nobody spoke of the storm"]);
        assert!(fused.iter().all(|line| !line.suspect), "{fused:?}");
    }

    #[test]
    fn layout_suspect_needs_every_shot() {
        let text = "the boats lay quiet against the stone wall";
        let mut a = obs(1, 0.9, &[(text, 90.0)]);
        a.body[0].layout_suspect = true;
        assert!(fuse(&[&a], 1)[0].suspect);
        let b = obs(2, 0.5, &[(text, 85.0)]);
        assert!(!fuse(&[&a, &b], 1)[0].suspect);
        let mut c = b;
        c.body[0].layout_suspect = true;
        assert!(fuse(&[&a, &c], 1)[0].suspect);
    }
}
