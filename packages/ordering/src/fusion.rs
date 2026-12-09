//! Multi-shot line fusion.
//!
//! The base shot's lines are the skeleton. Every other shot (best quality
//! first) is aligned to the current fused lines by a maximum-weight common
//! subsequence over lines (line similarity = character-trigram Dice,
//! short-circuited by exact equality and clear word-level Dice; only pairs
//! with similarity ≥ [`LINE_MATCH`] may align). Gaps cost nothing anywhere,
//! so the alignment is overlap-aware: a top-of-page shot and a bottom-of-page
//! shot align on their shared lines at any vertical offset. Lines whose text
//! is identical and unique on both sides anchor the alignment; the stretches
//! between anchors are searched banded around the offsets of textually
//! identical lines (and the main diagonal), or fully without any.
//!
//! A line may be **cut** (`OcrLine::cut_start` / `cut_end`: its text goes on
//! into a part of the page the shot did not see, under a hand or past the
//! frame edge). A cut line aligns with a line holding all its words (but a
//! fragment at the cut), and the left part of a line (cut at its end) with
//! its right part (cut at its start) when they share a word.
//!
//! Then, per aligned pair and per run of unaligned lines:
//!
//! * aligned pairs are merged at word level ([`MERGE_MIN_WORDS`] fuzzy word
//!   matches, the most contiguous of equally long matchings): matched words
//!   are voted on, and of the unmatched starts (and ends) a reading not cut
//!   there beats one that is, then a confidently read one, then one clearly
//!   longer **in letters** (the other was cut without a flag); starts of
//!   about the same length are two readings of the same words and the vote
//!   below decides. Counting tokens instead would let a garbled reading that
//!   splits one word into several ("fhe J nities" for "opportunities") pass
//!   for the longer one. So a left-cut and a right-cut reading of one line
//!   splice into the full line and a half line never replaces a full one.
//!   The left and right parts of a line cut by hands on opposite sides join
//!   at the words both read (or end to end), dropping fragments at the cuts;
//!   the joined line is cut only where its outer parts are. Lines that do
//!   not share enough words keep the better reading: a full one over a
//!   shorter cut one, then the more plausible;
//! * choices between readings prefer plausible text over raw recognizer
//!   confidence (ROVER-style): of two differing readings of one word (or
//!   run of words), the one [`bocr_lexicon::assess_word`] finds clearly more
//!   plausible wins, then the one more shots agree on (votes), then the more
//!   confident one; of two whole lines, a non-suspect one wins over a
//!   suspect one, then the higher [`bocr_lexicon::assess_line`] score;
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
//!   of the longer run extending the page. When a run holds a cut line
//!   (hands hid different parts of the page in each shot, so a line may be
//!   missing from one side entirely) it is paired in order instead, by a
//!   looser similarity that also pairs the two parts of a line sharing no
//!   word; the rest of the fused lines stay and the rest of the shot's are
//!   inserted;
//! * a shot sharing no line with the fused text yet is retried after the
//!   other shots (another shot may bridge it); one that never aligns is
//!   left out.
//!
//! Finally, a line at the top or bottom of the page read by a single shot
//! is dropped when at least [`ABSENT_MIN_SHOTS`] other shots showed that
//! place (inside their page image, not occluded, past their own first or
//! last line) and read nothing there: margin text such as a running footer
//! one shot took for body text.

use std::borrow::Cow;
use std::cell::OnceCell;

use bocr_lexicon::LineAssessment;
use bocr_ocr_models::{OcrLine, OcrWord};
use bocr_ordering_models::{FusedLine, LineRef, Observation, ObservationId};

use crate::geometry::{Frame, Sight};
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

/// Characters (letters and digits) by which the longer of two unmatched line
/// starts (or ends) must exceed 1.5 times the shorter to count as the other
/// reading being cut there; closer spans are two readings of the same words.
const EDGE_SPAN_SLACK: usize = 3;

/// Fewest other shots that must show nothing where a single shot read a
/// top or bottom line for that line to be dropped as margin text.
///
/// The other shots must show that place inside their page image, not
/// occluded and past their own first or last line: the line is then a
/// running footer or header the shot took for body text.
pub const ABSENT_MIN_SHOTS: usize = 2;

/// Fewest letters of a word for a typo-tolerant match where two parts of a
/// line cut on opposite sides overlap.
const JOIN_FUZZY_MIN_LETTERS: u64 = 6;

/// Line pitches between the lines around a doubtful line (suspect or cut,
/// read by one shot) below which another shot leaves no room for it (see
/// [`drop_margin_lines`]).
const INTERIOR_ROOM: f32 = 1.5;

/// Farthest reach past a hand, in word heights, over which a text line is
/// continued with the shot's typical slope when neither part has a slope of
/// its own (see [`line_pieces`]).
const PIECE_BLIND_REACH: f32 = 12.0;

/// Most distance, in word heights, between where a left part's text line
/// arrives past a hand and its right part's first word (see
/// [`line_pieces`]).
const PIECE_ROW_TOLERANCE: f32 = 0.6;

/// Fewest shared words for a cut line to align with a line containing them.
const CUT_MATCH_WORDS: usize = 2;

/// Where a line came from and what is known about its extent.
#[allow(clippy::struct_excessive_bools)] // Independent facts (layout, cuts, hole), no state machine.
struct Origin {
    source: ObservationId,
    /// Index of the line in the source observation's body.
    index: usize,
    confidence: f32,
    layout_suspect: bool,
    cut_start: bool,
    cut_end: bool,
    /// Whether part of the middle of the line is unseen (see [`Line::hole`]).
    hole: bool,
    /// Shot lines merged into this one.
    readings: Vec<LineRef>,
}

/// One line of one shot or a merged line. Trigrams are computed only when two
/// lines are not textually identical.
#[allow(clippy::struct_excessive_bools)] // Independent facts (layout, cuts, hole), no state machine.
struct Line<'a> {
    source: ObservationId,
    /// Index of the line in the source observation's body.
    index: usize,
    confidence: f32,
    words: Cow<'a, [OcrWord]>,
    /// Per word: how many shots read it this way, and the best competing
    /// reading (ROVER-style voting across shots). Empty: `votes` votes each,
    /// no competing readings (a single shot's line, or identical readings).
    tallies: Vec<Tally>,
    /// Votes of every word while `tallies` is empty.
    votes: u16,
    /// Whether every reading the line came from had a layout problem.
    layout_suspect: bool,
    /// Whether the text continues before the first word into an area the
    /// chosen readings of the line start did not see.
    cut_start: bool,
    /// Whether the text continues after the last word unseen.
    cut_end: bool,
    /// Whether words are missing between two of its words: the left and
    /// right parts of a printed line one shot read as separate lines on
    /// either side of a hand, joined, until a reading that saw the middle is
    /// merged in.
    hole: bool,
    /// Shot lines merged into this one; empty: only `(source, index)`
    /// (a single shot's line, no allocation).
    readings: Vec<LineRef>,
    /// Normalized hash of each word (0: no letters or digits), followed by
    /// the non-zero ones sorted (one allocation; see `hashes`/`sorted`).
    hash_buffer: Vec<u64>,
    /// Hash of the normalized words in order.
    key: u64,
    grams: OnceCell<Vec<u32>>,
    assessment: OnceCell<LineAssessment>,
}

impl<'a> Line<'a> {
    fn new(origin: Origin, words: Cow<'a, [OcrWord]>, tallies: Vec<Tally>) -> Self {
        Self::hashed(origin, words, tallies, None)
    }

    /// [`Line::new`] with the words' normalized hashes, when known.
    fn hashed(
        origin: Origin,
        words: Cow<'a, [OcrWord]>,
        tallies: Vec<Tally>,
        hashes: Option<&[u64]>,
    ) -> Self {
        let count = words.len();
        let mut hash_buffer: Vec<u64> = Vec::with_capacity(2 * count);
        match hashes {
            Some(hashes) if hashes.len() == count => hash_buffer.extend_from_slice(hashes),
            _ => hash_buffer.extend(words.iter().map(|word| token_hash(&word.text).unwrap_or(0))),
        }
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
            source: origin.source,
            index: origin.index,
            confidence: origin.confidence,
            words,
            tallies,
            votes: 1,
            layout_suspect: origin.layout_suspect,
            cut_start: origin.cut_start,
            cut_end: origin.cut_end,
            hole: origin.hole,
            readings: origin.readings,
            hash_buffer,
            key,
            grams: OnceCell::new(),
            assessment: OnceCell::new(),
        }
    }

    fn of(observation: &'a Observation, index: usize, hashes: Option<&[u64]>) -> Self {
        let line = &observation.body[index];
        Self::hashed(
            Origin {
                source: observation.id,
                index,
                confidence: line.confidence,
                layout_suspect: line.layout_suspect,
                cut_start: line.cut_start,
                cut_end: line.cut_end,
                hole: false,
                readings: Vec::new(),
            },
            Cow::Borrowed(&line.words),
            Vec::new(),
            hashes,
        )
    }

    /// Whether part of the line is unseen: cut at either end, or a hole.
    const fn cut(&self) -> bool {
        self.cut_start || self.cut_end || self.hole
    }

    /// Words at the line's cut ends that `other` does not have (fragments of
    /// words straddling the cut), 0-2.
    fn fragments(&self, other: &Self) -> usize {
        let hashes = self.hashes();
        let missing = |hash: Option<&u64>| {
            hash.is_some_and(|hash| *hash != 0 && other.sorted().binary_search(hash).is_err())
        };
        usize::from(self.cut_start && missing(hashes.first()))
            + usize::from(self.cut_end && hashes.len() > 1 && missing(hashes.last()))
    }

    /// Letters and digits of the line.
    fn span(&self) -> usize {
        span(&self.words)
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

    /// Votes for word `index` as read.
    fn votes(&self, index: usize) -> u16 {
        self.tallies
            .get(index)
            .map_or(self.votes, |tally| tally.votes)
    }

    /// The best competing reading of word `index` with its votes.
    fn runner_up(&self, index: usize) -> Option<&(OcrWord, u16)> {
        self.tallies
            .get(index)
            .and_then(|tally| tally.runner_up.as_deref())
    }

    /// Appends the tallies of words `range` to `out`.
    fn extend_tallies(&self, out: &mut Vec<Tally>, range: std::ops::Range<usize>) {
        if self.tallies.is_empty() {
            out.extend(range.map(|_| Tally {
                votes: self.votes,
                runner_up: None,
            }));
        } else {
            out.extend_from_slice(&self.tallies[range]);
        }
    }

    /// The shot lines merged into this one, ascending.
    fn readings(&self) -> Cow<'_, [LineRef]> {
        if self.readings.is_empty() {
            Cow::Owned(vec![LineRef {
                observation: self.source,
                line: u32::try_from(self.index).unwrap_or(u32::MAX),
            }])
        } else {
            Cow::Borrowed(&self.readings)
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
        let shared = intersection_multiset(self.sorted(), other.sorted());
        let words = ratio(2 * shared, self.sorted().len() + other.sorted().len());
        // A cut line (part hidden by a hand or the frame edge) is a run of
        // the full line's words: it aligns when nearly all its words are
        // there.
        if words < LINE_MATCH && shared > 0 && (self.cut() || other.cut()) {
            let smaller = self.sorted().len().min(other.sorted().len());
            // The left and right parts of one line (hands on either side)
            // share only the words both saw.
            // A cut line all of whose words (but a fragment at the cut) the
            // other line has is a part of it.
            let contained = |cut: &Self, whole: &Self| {
                cut.cut() && shared + cut.fragments(whole) >= cut.sorted().len()
            };
            if (shared >= CUT_MATCH_WORDS && shared * 5 >= smaller * 4)
                || contained(self, other)
                || contained(other, self)
                || complementary(self, other).is_some()
            {
                return LINE_MATCH;
            }
        }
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

/// Whether `a` and `b` are the two parts of one line that hands (or the
/// frame) cut on opposite sides: one cut only at its end (the left part),
/// the other only at its start. Returns whether `a` is the left part.
const fn complementary(a: &Line<'_>, b: &Line<'_>) -> Option<bool> {
    match (a.cut_start, a.cut_end, b.cut_start, b.cut_end) {
        (false, true, true, false) => Some(true),
        (true, false, false, true) => Some(false),
        _ => None,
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

/// Pairs `(i, j)` of textually identical lines whose text occurs once on
/// each side, ascending on both sides: the longest such chain.
fn unique_anchors(base: &[Line<'_>], other: &[Line<'_>]) -> Vec<(usize, usize)> {
    let keys = |lines: &[Line<'_>]| {
        let mut keys: Vec<(u64, usize)> = lines
            .iter()
            .enumerate()
            .filter(|(_, line)| !line.sorted().is_empty())
            .map(|(index, line)| (line.key, index))
            .collect();
        keys.sort_unstable();
        keys
    };
    let (base_keys, other_keys) = (keys(base), keys(other));
    let unique = |keys: &[(u64, usize)], at: usize| {
        (at == 0 || keys[at - 1].0 != keys[at].0)
            && keys.get(at + 1).is_none_or(|next| next.0 != keys[at].0)
    };
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < base_keys.len() && j < other_keys.len() {
        match base_keys[i].0.cmp(&other_keys[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                if unique(&base_keys, i) && unique(&other_keys, j) {
                    pairs.push((base_keys[i].1, other_keys[j].1));
                }
                i += 1;
                j += 1;
            }
        }
    }
    pairs.sort_unstable();
    // Longest chain increasing in `j` (patience sorting with predecessors).
    let mut tails: Vec<usize> = Vec::new();
    let mut previous = vec![usize::MAX; pairs.len()];
    for pair in 0..pairs.len() {
        let at = tails.partition_point(|&tail| pairs[tail].1 < pairs[pair].1);
        if at > 0 {
            previous[pair] = tails[at - 1];
        }
        if at == tails.len() {
            tails.push(pair);
        } else {
            tails[at] = pair;
        }
    }
    let mut chain = Vec::with_capacity(tails.len());
    let mut link = tails.last().copied().unwrap_or(usize::MAX);
    while link != usize::MAX {
        chain.push(pairs[link]);
        link = previous[link];
    }
    chain.reverse();
    chain
}

/// Maximum-weight common subsequence of lines (gaps are free, so leading and
/// trailing overhangs on either side cost nothing).
///
/// Lines whose text is identical and unique on both sides anchor the
/// alignment (the longest chain of them); the stretches between anchors are
/// aligned by [`align_span`]. Without anchors the whole is.
fn align(base: &[Line<'_>], other: &[Line<'_>]) -> Vec<Step> {
    let (n, m) = (base.len(), other.len());
    // Fast path: same number of lines, each matching its counterpart.
    if n == m && (0..n).all(|i| base[i].similarity(&other[i]) >= LINE_MATCH) {
        return (0..n).map(|i| Step::Pair(i, i)).collect();
    }
    let anchors = unique_anchors(base, other);
    if anchors.is_empty() {
        return align_span(base, other);
    }
    let mut steps = Vec::with_capacity(n + m);
    let (mut from_i, mut from_j) = (0, 0);
    for (i, j) in anchors.into_iter().chain(std::iter::once((n, m))) {
        let span = align_span(&base[from_i..i], &other[from_j..j]);
        steps.extend(span.into_iter().map(|step| match step {
            Step::Pair(a, b) => Step::Pair(a + from_i, b + from_j),
            Step::OnlyBase(a) => Step::OnlyBase(a + from_i),
            Step::OnlyOther(b) => Step::OnlyOther(b + from_j),
        }));
        if i < n {
            steps.push(Step::Pair(i, j));
        }
        (from_i, from_j) = (i + 1, j + 1);
    }
    steps
}

/// Maximum-weight common subsequence of two stretches of lines. Pairs are
/// considered near identical-line offsets and the main diagonal, or
/// everywhere when no line is identical.
fn align_span(base: &[Line<'_>], other: &[Line<'_>]) -> Vec<Step> {
    let (n, m) = (base.len(), other.len());
    if n == 0 || m == 0 {
        return (0..n)
            .map(Step::OnlyBase)
            .chain((0..m).map(Step::OnlyOther))
            .collect();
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

/// Similarity of two unaligned lines between the same aligned neighbors at
/// or above which [`relaxed_align`] pairs them.
const RELAXED_MATCH: f32 = 0.3;

/// Whether `cut` is a cut line at least half of whose words (typo-tolerant)
/// are in `whole`, in order.
fn cut_inside(cut: &Line<'_>, whole: &Line<'_>) -> bool {
    if !cut.cut() || cut.words.is_empty() {
        return false;
    }
    let pairs = word_pairs(&word_keys(cut, whole), &word_keys(whole, cut));
    !pairs.is_empty() && pairs.len() * 2 >= cut.words.len()
}

/// Order-preserving pairing of two runs of unaligned lines (between the
/// same aligned lines, or at the same end of the page): pairs need
/// similarity ≥ [`RELAXED_MATCH`], or are the two parts of a line cut on
/// opposite sides (see [`complementary`]), which may share no word.
fn relaxed_align(base: &[Line<'_>], other: &[Line<'_>]) -> Vec<Step> {
    let (n, m) = (base.len(), other.len());
    let width = m + 1;
    let mut score = vec![0.0_f32; (n + 1) * width];
    let mut direction = vec![0_u8; (n + 1) * width];
    for i in 0..=n {
        for j in 0..=m {
            let cell = i * width + j;
            if i == 0 && j == 0 {
                continue;
            }
            let mut best = (f32::NEG_INFINITY, 0_u8);
            if i > 0 && j > 0 {
                let (b, o) = (&base[i - 1], &other[j - 1]);
                let mut similarity = b.similarity(o);
                if similarity < RELAXED_MATCH
                    && (complementary(b, o).is_some() || cut_inside(b, o) || cut_inside(o, b))
                {
                    similarity = RELAXED_MATCH;
                }
                if similarity >= RELAXED_MATCH {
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

/// Bonus of a word match right after another in [`word_pairs`].
const CONTIGUOUS: u32 = 1;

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
    // Two states per cell: the best score of the prefixes ending with the
    // pair of their last words (`ended`), and the best overall (`best`). A
    // pair right after another pair earns a bonus, so of equally many
    // matches the most contiguous wins (a repeated word such as "the" must
    // not stretch the match block).
    let width = columns + 1;
    let mut ended = vec![0_u32; (rows + 1) * width];
    let mut best = vec![0_u32; (rows + 1) * width];
    for i in 1..=rows {
        for j in 1..=columns {
            let cell = i * width + j;
            let diagonal = cell - width - 1;
            let matched = word_match(first[i - 1], second[j - 1]);
            ended[cell] = if matched > 0 {
                matched
                    + if ended[diagonal] > 0 {
                        best[diagonal].max(ended[diagonal] + CONTIGUOUS)
                    } else {
                        best[diagonal]
                    }
            } else {
                0
            };
            best[cell] = ended[cell].max(best[cell - width]).max(best[cell - 1]);
        }
    }
    let mut pairs = Vec::new();
    let (mut i, mut j) = (rows, columns);
    // Whether the next step back must be the pair ending at (i, j).
    let mut must_pair = false;
    while i > 0 && j > 0 {
        let cell = i * width + j;
        let diagonal = cell - width - 1;
        if must_pair || (ended[cell] > 0 && ended[cell] == best[cell]) {
            pairs.push((i - 1, j - 1));
            let matched = word_match(first[i - 1], second[j - 1]);
            // Continue with the pair before when the bonus was used.
            must_pair = ended[diagonal] > 0
                && ended[cell] == matched + ended[diagonal] + CONTIGUOUS
                && ended[diagonal] + CONTIGUOUS > best[diagonal];
            i -= 1;
            j -= 1;
        } else if best[cell] == best[cell - width] {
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

/// Letters and digits of `words`: how much of a line they cover, whatever
/// the tokenization (a garbled reading splits one word into several tokens).
fn span(words: &[OcrWord]) -> usize {
    words
        .iter()
        .map(|word| word.text.chars().filter(|c| c.is_alphanumeric()).count())
        .sum()
}

/// Whether the words `run` of `full` between two matched words are an extra
/// reading (a stray mark read as "2") that more shots read nothing for: the
/// words around the place in `empty` (where its next word is `next`) carry
/// at least two votes more than the run, and `empty` has no hole (where
/// nothing may simply be unseen).
fn outvoted_extra(
    (full, run): (&Line<'_>, std::ops::Range<usize>),
    (empty, next): (&Line<'_>, usize),
) -> bool {
    if empty.hole || next == 0 || next >= empty.words.len() {
        return false;
    }
    let around = empty.votes(next - 1).min(empty.votes(next));
    let extra = run.map(|index| full.votes(index)).max().unwrap_or(0);
    around >= extra.saturating_add(2)
}

/// Whether one side's words at a line's start (`at_start`) or end are an
/// extra reading that more shots contradict: the other side is empty there
/// and not cut (its readings saw the line start or end there), this side is
/// cut there (it reached on past a hand or the crop edge, e.g. into the
/// neighbour page's text), and the other side's word next to the edge has
/// at least two votes more than any word of the extra run.
fn outvoted_edge(
    (x, edge_x, cut_x): (&Line<'_>, &std::ops::Range<usize>, bool),
    (y, edge_y, cut_y): (&Line<'_>, &std::ops::Range<usize>, bool),
    at_start: bool,
) -> bool {
    let check = |full: &Line<'_>,
                 run: &std::ops::Range<usize>,
                 empty: &Line<'_>,
                 at: &std::ops::Range<usize>| {
        let next = if at_start {
            at.end
        } else {
            at.start.checked_sub(1)?
        };
        let around = empty.votes(next);
        let extra = run
            .clone()
            .map(|index| full.votes(index))
            .max()
            .unwrap_or(0);
        Some(around >= extra.saturating_add(2))
    };
    if edge_x.is_empty() && !edge_y.is_empty() && !cut_x && cut_y {
        return check(y, edge_y, x, edge_x).unwrap_or(false);
    }
    if edge_y.is_empty() && !edge_x.is_empty() && !cut_y && cut_x {
        return check(x, edge_x, y, edge_y).unwrap_or(false);
    }
    false
}

/// Mean votes of words `range` of `line`.
fn mean_votes(line: &Line<'_>, range: std::ops::Range<usize>) -> f32 {
    if range.is_empty() {
        return 0.0;
    }
    let count = range.len();
    let total: u32 = range.map(|index| u32::from(line.votes(index))).sum();
    ratio(usize::try_from(total).unwrap_or(usize::MAX), count)
}

/// Chooses between two non-empty readings of the same stretch of a line
/// that do not align word by word (e.g. "practical" and "ll wheal"): the
/// clearly more plausible run (by more than [`PLAUSIBILITY_MARGIN`]), then
/// the one more shots agree on, then the more confident one; ties go to `x`
/// when `prefer_x`. Returns whether `x` won.
fn pick_run(
    (x, run_x): (&Line<'_>, std::ops::Range<usize>),
    (y, run_y): (&Line<'_>, std::ops::Range<usize>),
    prefer_x: bool,
) -> bool {
    let (words_x, words_y) = (&x.words[run_x.clone()], &y.words[run_y.clone()]);
    let (score_x, score_y) = (run_plausibility(words_x), run_plausibility(words_y));
    if (score_x - score_y).abs() > PLAUSIBILITY_MARGIN {
        return score_x > score_y;
    }
    let (votes_x, votes_y) = (mean_votes(x, run_x), mean_votes(y, run_y));
    if (votes_x - votes_y).abs() >= 0.5 {
        return votes_x > votes_y;
    }
    let (confidence_x, confidence_y) = (mean_confidence(words_x), mean_confidence(words_y));
    if (confidence_x - confidence_y).abs() > f32::EPSILON {
        return confidence_x > confidence_y;
    }
    prefer_x
}

/// Chooses between the unmatched starts (`at_start`) or ends of two merged
/// lines. Returns whether `x` won.
///
/// An empty side loses (its reading did not see that part). Otherwise a
/// reading not cut there (it saw the line's edge) wins over one that is (a
/// hand or the frame hid the rest), then a confidently read side over one
/// that is not, then a clearly longer side (by letters, see
/// [`EDGE_SPAN_SLACK`]: the other reading was cut there without being
/// flagged); sides of about the same length are two readings of the same
/// words and [`pick_run`] decides. Word counts are not compared: a garbled
/// reading often splits one word into several tokens ("fhe J nities" for
/// "opportunities").
fn pick_edge(
    (x, edge_x): (&Line<'_>, std::ops::Range<usize>),
    (y, edge_y): (&Line<'_>, std::ops::Range<usize>),
    at_start: bool,
    prefer_x: bool,
) -> bool {
    if edge_x.is_empty() || edge_y.is_empty() {
        return edge_y.is_empty();
    }
    let (cut_x, cut_y) = if at_start {
        (x.cut_start, y.cut_start)
    } else {
        (x.cut_end, y.cut_end)
    };
    if cut_x != cut_y {
        return cut_y;
    }
    let (a, b) = (&x.words[edge_x.clone()], &y.words[edge_y.clone()]);
    let (good_a, good_b) = (
        mean_confidence(a) >= EDGE_MIN_CONFIDENCE,
        mean_confidence(b) >= EDGE_MIN_CONFIDENCE,
    );
    if good_a != good_b {
        return good_a;
    }
    let (span_a, span_b) = (span(a), span(b));
    let (short, long) = (span_a.min(span_b), span_a.max(span_b));
    if long >= short * 3 / 2 + EDGE_SPAN_SLACK {
        return span_a > span_b;
    }
    pick_run((x, edge_x), (y, edge_y), prefer_x)
}

/// A line being spliced from two readings `x` and `y`.
struct Builder {
    words: Vec<OcrWord>,
    tallies: Vec<Tally>,
    /// Words taken from `x` and from `y`.
    counts: (usize, usize),
    prefer_x: bool,
    /// Whether the spliced line is still cut at its start and end.
    cut: (bool, bool),
}

impl Builder {
    fn new(capacity: usize, prefer_x: bool) -> Self {
        Self {
            words: Vec::with_capacity(capacity),
            tallies: Vec::with_capacity(capacity),
            counts: (0, 0),
            prefer_x,
            cut: (false, false),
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
    /// invented on the other, unless more shots read nothing there (see
    /// [`outvoted_extra`]); otherwise [`pick_run`] decides.
    fn gap(
        &mut self,
        (x, gap_x): (&Line<'_>, std::ops::Range<usize>),
        (y, gap_y): (&Line<'_>, std::ops::Range<usize>),
    ) {
        if !gap_x.is_empty() && gap_x.len() == gap_y.len() {
            self.vote_run((x, gap_x.start), (y, gap_y.start), gap_x.len());
            return;
        }
        if gap_x.is_empty() && gap_y.is_empty() {
            return;
        }
        let use_x = if gap_x.is_empty() || gap_y.is_empty() {
            let (full, run, empty, gap) = if gap_x.is_empty() {
                (y, gap_y.clone(), x, gap_x.start)
            } else {
                (x, gap_x.clone(), y, gap_y.start)
            };
            if outvoted_extra((full, run), (empty, gap)) {
                return;
            }
            !gap_x.is_empty()
        } else {
            pick_run((x, gap_x.clone()), (y, gap_y.clone()), self.prefer_x)
        };
        if use_x {
            self.take(x, gap_x, true);
        } else {
            self.take(y, gap_y, false);
        }
    }

    /// Fills an unmatched start (`at_start`) or end: voted word by word
    /// when equally long (and then cut only when both readings are), else
    /// the side [`pick_edge`] chooses, with its cut flag.
    fn edge(
        &mut self,
        (x, edge_x): (&Line<'_>, std::ops::Range<usize>),
        (y, edge_y): (&Line<'_>, std::ops::Range<usize>),
        at_start: bool,
    ) {
        let (cut_x, cut_y) = if at_start {
            (x.cut_start, y.cut_start)
        } else {
            (x.cut_end, y.cut_end)
        };
        let cut = if edge_x.len() == edge_y.len() {
            self.vote_run((x, edge_x.start), (y, edge_y.start), edge_x.len());
            cut_x && cut_y
        } else if outvoted_edge((x, &edge_x, cut_x), (y, &edge_y, cut_y), at_start) {
            // Readings that saw the line end there outvote one reaching on
            // past a hand or the crop edge (into a neighbour page's text).
            false
        } else if pick_edge(
            (x, edge_x.clone()),
            (y, edge_y.clone()),
            at_start,
            self.prefer_x,
        ) {
            self.take(x, edge_x, true);
            cut_x
        } else {
            self.take(y, edge_y, false);
            cut_y
        };
        if at_start {
            self.cut.0 = cut;
        } else {
            self.cut.1 = cut;
        }
    }
}

/// Word-level merge of two aligned readings of one line, or `None` when they
/// share fewer than [`MERGE_MIN_WORDS`] words or the shared words are not
/// one dense block.
fn splice<'a>(x: &Line<'a>, y: &Line<'a>) -> Option<Line<'a>> {
    if let Some(x_left) = complementary(x, y) {
        return Some(join(x, y, x_left));
    }
    let pairs = word_pairs(&word_keys(x, y), &word_keys(y, x));
    let (&(p0, q0), &(p1, q1)) = (pairs.first()?, pairs.last()?);
    let span = (p1 - p0 + 1).max(q1 - q0 + 1);
    // A line with a hole matches the full line's words on both sides of the
    // hole only: its matches are not one dense block.
    let dense = x.hole || y.hole || pairs.len() * 5 >= span * 3;
    if pairs.len() < MERGE_MIN_WORDS || !dense {
        return None;
    }
    let prefer_x = if x.layout_suspect == y.layout_suspect {
        x.confidence >= y.confidence
    } else {
        y.layout_suspect
    };
    let mut builder = Builder::new(x.words.len().max(y.words.len()) + 2, prefer_x);
    builder.edge((x, 0..p0), (y, 0..q0), true);
    for (k, &(p, q)) in pairs.iter().enumerate() {
        builder.vote(x, p, y, q);
        if let Some(&(next_p, next_q)) = pairs.get(k + 1) {
            builder.gap((x, p + 1..next_p), (y, q + 1..next_q));
        }
    }
    builder.edge(
        (x, p1 + 1..x.words.len()),
        (y, q1 + 1..y.words.len()),
        false,
    );
    let (from_x, from_y) = builder.counts;
    let (source, index) = if from_x >= from_y {
        (x.source, x.index)
    } else {
        (y.source, y.index)
    };
    Some(Line::new(
        Origin {
            source,
            index,
            confidence: x.confidence.max(y.confidence),
            layout_suspect: x.layout_suspect && y.layout_suspect,
            cut_start: builder.cut.0,
            cut_end: builder.cut.1,
            hole: x.hole && y.hole,
            readings: merged_readings(x, y),
        },
        Cow::Owned(builder.words),
        builder.tallies,
    ))
}

/// The left part of a line joined to its right part (see
/// [`complementary`]): poorly read fragments at the cuts are dropped, and
/// the words both saw (the longest run ending the left part that, word for
/// word, starts the right part) are voted on once.
fn join<'a>(x: &Line<'a>, y: &Line<'a>, x_left: bool) -> Line<'a> {
    let (left, right) = if x_left { (x, y) } else { (y, x) };
    let (left_end, right_start, overlap) = join_point(left, right);
    let mut builder = Builder::new(left.words.len() + right.words.len(), x_left);
    builder.take(left, 0..left_end - overlap, x_left);
    for t in 0..overlap {
        if x_left {
            builder.vote(left, left_end - overlap + t, right, right_start + t);
        } else {
            builder.vote(right, right_start + t, left, left_end - overlap + t);
        }
    }
    builder.take(right, right_start + overlap..right.words.len(), !x_left);
    let source = if left_end >= right.words.len() - right_start {
        left
    } else {
        right
    };
    Line::new(
        Origin {
            source: source.source,
            index: source.index,
            confidence: x.confidence.max(y.confidence),
            layout_suspect: x.layout_suspect && y.layout_suspect,
            cut_start: left.cut_start,
            cut_end: right.cut_end,
            hole: x.hole || y.hole,
            readings: merged_readings(x, y),
        },
        Cow::Owned(builder.words),
        builder.tallies,
    )
}

/// Where the left part of a line meets its right part: `(end of the left
/// part, start of the right part, words both read)`. The words both read
/// are the longest run ending the left part that, word for word
/// (typo-tolerant), starts the right part; a word at either cut may be a
/// fragment of a word straddling it (the visible start of a word the right
/// part reads whole, the visible end of one the left part reads whole, or
/// any poorly read word) and is then left out. Without any shared word only
/// poorly read edge words are left out.
fn join_point(left: &Line<'_>, right: &Line<'_>) -> (usize, usize, usize) {
    let (left_keys, right_keys) = (word_keys(left, right), word_keys(right, left));
    let (n, m) = (left.words.len(), right.words.len());
    let poor = |word: &OcrWord| word.confidence < EDGE_MIN_CONFIDENCE;
    let normal = |word: &OcrWord| crate::text::normalize_token(&word.text);
    // Typo-tolerant matches only for longer words: two short words
    // sharing half their letters are often different words.
    let same = |a: (u64, u64), b: (u64, u64)| match word_match(a, b) {
        0 => false,
        10 => true,
        _ => a.1 >> 58 >= JOIN_FUZZY_MIN_LETTERS,
    };
    let overlap = |end: usize, start: usize| {
        (1..=end.min(m - start))
            .rev()
            .find(|&length| {
                (0..length).all(|t| same(left_keys[end - length + t], right_keys[start + t]))
            })
            .unwrap_or(0)
    };
    let mut best = (n, 0, overlap(n, 0));
    for (end, start) in [(n.saturating_sub(1), 0), (n, 1), (n.saturating_sub(1), 1)] {
        if start > m || end == 0 {
            continue;
        }
        let length = overlap(end, start);
        if length == 0 || length <= best.2 {
            continue;
        }
        // A left-out left word is the start of the word after the shared
        // ones; a left-out right word the end of the word before them.
        let left_ok = end == n || {
            let dropped = &left.words[end];
            poor(dropped)
                || right.words.get(start + length).is_some_and(|word| {
                    let (fragment, whole) = (normal(dropped), normal(word));
                    !fragment.is_empty() && whole.starts_with(&fragment)
                })
        };
        let right_ok = start == 0 || {
            let dropped = &right.words[0];
            poor(dropped)
                || (end - length)
                    .checked_sub(1)
                    .and_then(|index| left.words.get(index))
                    .is_some_and(|word| {
                        let (fragment, whole) = (normal(dropped), normal(word));
                        !fragment.is_empty() && whole.ends_with(&fragment)
                    })
        };
        if left_ok && right_ok {
            best = (end, start, length);
        }
    }
    if best.2 == 0 {
        let end = n - usize::from(left.words.last().is_some_and(poor));
        let start = usize::from(right.words.first().is_some_and(poor));
        return (end, start.min(m), 0);
    }
    best
}

/// The union of two ascending reading lists.
fn merged_readings(a: &Line<'_>, b: &Line<'_>) -> Vec<LineRef> {
    let (a, b) = (a.readings(), b.readings());
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(&a);
    out.extend_from_slice(&b);
    out.sort_unstable();
    out.dedup();
    out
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
    if x.hashes()[p] != 0
        && x.hashes()[p] == y.hashes()[q]
        && x.runner_up(p).is_none()
        && y.runner_up(q).is_none()
    {
        let (word_x, word_y) = (&x.words[p], &y.words[q]);
        let take_x = match word_x.confidence.total_cmp(&word_y.confidence) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => prefer_x,
        };
        let tally = Tally {
            votes: x.votes(p).saturating_add(y.votes(q)),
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
        add(&line.words[index], line.votes(index), is_x);
    }
    for (line, index, _) in [first, second] {
        if let Some((word, votes)) = line.runner_up(index) {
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

/// The better of two whole readings of one line: a full reading over a
/// shorter cut one, then a non-suspect reading over a suspect one, then the
/// more plausible, then the more confident (ties keep `current`). Identical
/// readings add up their votes.
fn better<'a>(current: Line<'a>, candidate: Line<'a>) -> Line<'a> {
    let candidate_wins = if current.cut() != candidate.cut()
        && (if current.cut() {
            current.span() <= candidate.span()
        } else {
            candidate.span() <= current.span()
        }) {
        // A shorter cut reading never replaces a full one.
        current.cut()
    } else if current.key == candidate.key {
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
        winner.hole &= loser.hole;
        if winner.tallies.is_empty() && loser.tallies.is_empty() {
            winner.votes = winner.votes.saturating_add(loser.votes);
        } else {
            let mut tallies = Vec::with_capacity(winner.words.len());
            winner.extend_tallies(&mut tallies, 0..winner.words.len());
            for (index, tally) in tallies.iter_mut().enumerate() {
                tally.votes = tally.votes.saturating_add(loser.votes(index));
            }
            winner.tallies = tallies;
        }
    }
    winner.readings = merged_readings(&winner, &loser);
    winner
}

/// Merges two readings of one line: word by word when they share words,
/// else the better one (see [`better`]). When exactly one reading has a
/// layout problem (holes, mixed rows) and the other covers about as much of
/// the line (by letters: a garbled reading may have more tokens; a shorter
/// one is a cut line and is spliced as usual), the other is kept whole
/// unless the splice is clearly longer (complementary left/right crops):
/// words spliced from a mixed-up line (page curl joins halves of two lines,
/// all real words) would only spoil it.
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
        let clean_span = clean.span();
        if clean_span + EDGE_SPAN_SLACK * 2 >= broken.span() {
            return match splice(&current, &candidate) {
                Some(spliced)
                    if spliced.span() >= clean_span + 3 * EDGE_SPAN_SLACK
                        && spliced.words.len() >= clean.words.len() + 2 =>
                {
                    spliced
                }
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
    } else if base.iter().chain(&other).any(Line::cut) {
        // Hands hid different parts of the page in each shot: lines of one
        // run may be missing from the other, and the parts of a line cut on
        // opposite sides may share no word. Pair them in order where they
        // may be one line, keep the rest of the fused lines and insert the
        // rest of the shot's.
        let steps = relaxed_align(&base, &other);
        let mut base: Vec<Option<Line<'a>>> = base.into_iter().map(Some).collect();
        let mut other: Vec<Option<Line<'a>>> = other.into_iter().map(Some).collect();
        for step in steps {
            match step {
                Step::Pair(i, j) => {
                    if let (Some(b), Some(o)) = (base[i].take(), other[j].take()) {
                        out.push(merge_pair(b, o));
                    }
                }
                Step::OnlyBase(i) => out.extend(base[i].take()),
                Step::OnlyOther(j) => out.extend(other[j].take().filter(Line::insertable)),
            }
        }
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

/// The lines of `observation`; `hashes`: its words' normalized hashes (all
/// lines in order), when known.
///
/// Pieces of one printed line that OCR read as separate lines on either side
/// of a hand are joined first (see [`line_pieces`]); the joined line has a
/// [`hole`](Line::hole) where the hand was.
fn lines_of<'a>(observation: &'a Observation, hashes: Option<&[u64]>) -> Vec<Line<'a>> {
    let body = &observation.body;
    let mut starts = Vec::with_capacity(body.len() + 1);
    let mut start = 0;
    for line in body {
        starts.push(start);
        start += line.words.len();
    }
    starts.push(start);
    let line_hashes = |index: usize| hashes.and_then(|h| h.get(starts[index]..starts[index + 1]));
    let pieces = line_pieces(body);
    let mut out = Vec::with_capacity(body.len());
    for (index, chain) in pieces.iter().enumerate() {
        match chain.as_slice() {
            [] => {}
            [only] => out.push(Line::of(observation, *only, line_hashes(*only))),
            chain => out.push(joined(observation, chain, hashes, &starts, index)),
        }
    }
    out
}

/// Joins pieces `chain` (indices into the body, left to right) of one
/// printed line into a line with a hole.
/// `hashes`: the observation's word hashes (all lines), `starts`: where
/// each line's words start in them.
fn joined<'a>(
    observation: &'a Observation,
    chain: &[usize],
    hashes: Option<&[u64]>,
    starts: &[usize],
    head: usize,
) -> Line<'a> {
    let body = &observation.body;
    let mut words = Vec::new();
    let mut all_hashes: Option<Vec<u64>> = hashes.map(|_| Vec::new());
    for &piece in chain {
        words.extend_from_slice(&body[piece].words);
        let piece_hashes = hashes.and_then(|h| h.get(starts[piece]..starts[piece + 1]));
        match (all_hashes.as_mut(), piece_hashes) {
            (Some(out), Some(piece_hashes)) => out.extend_from_slice(piece_hashes),
            _ => all_hashes = None,
        }
    }
    let (first, last) = (&body[chain[0]], &body[chain[chain.len() - 1]]);
    let mut readings: Vec<LineRef> = chain
        .iter()
        .map(|&piece| LineRef {
            observation: observation.id,
            line: u32::try_from(piece).unwrap_or(u32::MAX),
        })
        .collect();
    readings.sort_unstable();
    let confidence = chain
        .iter()
        .map(|&piece| body[piece].confidence)
        .fold(f32::INFINITY, f32::min);
    Line::hashed(
        Origin {
            source: observation.id,
            index: head,
            confidence,
            layout_suspect: chain.iter().all(|&piece| body[piece].layout_suspect),
            cut_start: first.cut_start,
            cut_end: last.cut_end,
            hole: true,
            readings,
        },
        Cow::Owned(words),
        Vec::new(),
        all_hashes.as_deref(),
    )
}

/// Center of a box in pixels.
#[allow(clippy::cast_precision_loss)] // Image coordinates are far below 2^24.
fn center(bbox: &bocr_ocr_models::BBox) -> (f32, f32) {
    (
        (bbox.left + bbox.right) as f32 / 2.0,
        (bbox.top + bbox.bottom) as f32 / 2.0,
    )
}

/// Slope (pixels down per pixel right) of a line's text from its first and
/// last word, when they are at least `span` pixels apart.
fn slope(line: &OcrLine, span: f32) -> Option<f32> {
    let (first, last) = (line.words.first()?, line.words.last()?);
    let ((x0, y0), (x1, y1)) = (center(&first.bbox), center(&last.bbox));
    (x1 - x0 >= span).then(|| (y1 - y0) / (x1 - x0))
}

/// Per body line in order: the pieces (indices, left to right) of the
/// printed line it starts, or nothing when it continues one started
/// earlier, or just itself.
///
/// A line cut at its end and a line cut at its start to its right are the
/// left and right parts of one printed line a hand covered the middle of
/// when the right part's first word lies where the left part's text line,
/// continued past the hand, arrives: within [`PIECE_ROW_TOLERANCE`] of a
/// word height. The text line is continued with the slope of the parts'
/// own words (a tilted or curled page: the right end of a row can sit
/// lower than the next row's left end), else the shot's typical slope.
/// Closest fits pair first; chains of parts form one line, headed by the
/// leftmost part.
fn line_pieces(body: &[OcrLine]) -> Vec<Vec<usize>> {
    if !body.iter().any(|line| line.cut_end) || !body.iter().any(|line| line.cut_start) {
        return (0..body.len()).map(|index| vec![index]).collect();
    }
    #[allow(clippy::cast_precision_loss)] // Pixel heights.
    let mut heights: Vec<f32> = body
        .iter()
        .flat_map(|line| line.words.iter().map(|word| word.bbox.height() as f32))
        .filter(|h| *h > 0.0)
        .collect();
    heights.sort_unstable_by(f32::total_cmp);
    let height = heights
        .get(heights.len() / 2)
        .copied()
        .unwrap_or(1.0)
        .max(1.0);
    let mut slopes: Vec<f32> = body
        .iter()
        .filter_map(|line| slope(line, 8.0 * height))
        .collect();
    slopes.sort_unstable_by(f32::total_cmp);
    let typical = slopes.get(slopes.len() / 2).copied().unwrap_or(0.0);
    // Candidate pairs (misfit, left, right).
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    for (index, line) in body.iter().enumerate() {
        let Some(last) = line.words.last().filter(|_| line.cut_end) else {
            continue;
        };
        let (x0, y0) = center(&last.bbox);
        for (other, piece) in body.iter().enumerate() {
            let Some(first) = piece
                .words
                .first()
                .filter(|_| piece.cut_start && other != index)
            else {
                continue;
            };
            #[allow(clippy::cast_precision_loss)] // Pixel coordinates.
            let gap_ok = piece.bbox.left as f32 >= line.bbox.right as f32 - height;
            if !gap_ok {
                continue;
            }
            let (x1, y1) = center(&first.bbox);
            let own: Vec<f32> = [slope(line, 3.0 * height), slope(piece, 3.0 * height)]
                .into_iter()
                .flatten()
                .collect();
            // Without the parts' own slope, only a short reach past the
            // hand is predictable (a curled page bends more than the
            // typical slope says).
            if own.is_empty() && x1 - x0 > PIECE_BLIND_REACH * height {
                continue;
            }
            let tilt = if own.is_empty() {
                typical
            } else {
                own.iter().sum::<f32>() / ratio(own.len(), 1)
            };
            let misfit = ((x1 - x0).mul_add(tilt, y0) - y1).abs() / height;
            if misfit <= PIECE_ROW_TOLERANCE {
                candidates.push((misfit, index, other));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut right: Vec<Option<usize>> = vec![None; body.len()];
    let mut has_left = vec![false; body.len()];
    for (_, left, piece) in candidates {
        if right[left].is_none() && !has_left[piece] {
            right[left] = Some(piece);
            has_left[piece] = true;
        }
    }
    (0..body.len())
        .map(|index| {
            if has_left[index] {
                return Vec::new();
            }
            let mut chain = vec![index];
            let mut current = index;
            while let Some(next) = right[current] {
                if chain.contains(&next) {
                    break;
                }
                chain.push(next);
                current = next;
            }
            chain
        })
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
    fuse_hashed(members, base, &[])
}

/// [`fuse`] with each member's word hashes
/// ([`Fingerprint::word_hashes`](crate::Fingerprint::word_hashes), same
/// order as `members`; empty: compute them).
pub fn fuse_hashed(
    members: &[&Observation],
    base: ObservationId,
    hashes: &[&[u64]],
) -> Vec<FusedLine> {
    let hashes_of = |index: usize| hashes.get(index).copied();
    let Some(base_index) = members.iter().position(|obs| obs.id == base) else {
        return Vec::new();
    };
    let mut others: Vec<usize> = (0..members.len()).filter(|i| *i != base_index).collect();
    others.sort_by(|&a, &b| {
        members[b]
            .quality_score
            .total_cmp(&members[a].quality_score)
            .then(members[a].id.cmp(&members[b].id))
    });
    let mut fused = lines_of(members[base_index], hashes_of(base_index));
    let mut pending: Vec<Vec<Line<'_>>> = others
        .into_iter()
        .map(|index| lines_of(members[index], hashes_of(index)))
        .collect();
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
    let lines: Vec<FusedLine> = fused
        .into_iter()
        .map(|line| trim_outvoted_tail(line, members))
        .map(|line| {
            let mut assessment = line.assessment();
            if assessment.suspect && confirmed(&line, &assessment, members) {
                assessment.suspect = false;
            }
            FusedLine {
                text: line.text(),
                confidence: line.confidence,
                source: line.source,
                source_line: u32::try_from(line.index).unwrap_or(u32::MAX),
                plausibility: assessment.score,
                suspect: assessment.suspect,
                cut_start: line.cut_start,
                // A hole no reading filled: the text goes on unseen after
                // its left part.
                cut_end: line.cut_end || line.hole,
                readings: line.readings().into_owned(),
            }
        })
        .collect();
    // Absorbing pieces brings others next to their line: until none is left.
    let mut lines = drop_fragment_lines(lines);
    for _ in 0..PIECE_PASSES {
        let before = lines.len();
        lines = absorb_pieces(lines);
        if lines.len() == before {
            break;
        }
    }
    drop_margin_lines(lines, members)
}

/// Drops the words a fused line has past where most of its readings end.
///
/// When the line is cut at its end (its last words came from a reading
/// that went on past a hand or the crop edge, e.g. into the neighbour
/// page's text) but at least two more of its readings are not cut there and
/// end at the same earlier word, the line ends there: the words after it
/// are dropped and the line is no longer cut.
fn trim_outvoted_tail<'a>(line: Line<'a>, members: &[&'a Observation]) -> Line<'a> {
    if !line.cut_end || line.words.len() < 2 {
        return line;
    }
    let readings = line.readings();
    let hashes = line.hashes();
    let (mut uncut_ends, mut cut_ends) = (Vec::new(), Vec::new());
    for reading in readings.iter() {
        let Some(read) = members
            .iter()
            .find(|o| o.id == reading.observation)
            .and_then(|o| o.body.get(usize::try_from(reading.line).ok()?))
        else {
            continue;
        };
        let Some(hash) = read.words.last().and_then(|w| token_hash(&w.text)) else {
            continue;
        };
        if read.cut_end {
            cut_ends.push(hash);
        } else {
            uncut_ends.push(hash);
        }
    }
    // The fused word the uncut readings end on, the last one at most.
    let mut best: Option<(usize, usize)> = None;
    for &end in &uncut_ends {
        let Some(at) = hashes[..hashes.len() - 1].iter().rposition(|h| *h == end) else {
            continue;
        };
        let count = uncut_ends.iter().filter(|other| **other == end).count();
        if best.is_none_or(|(_, votes)| count > votes) {
            best = Some((at, count));
        }
    }
    let Some((at, votes)) = best else {
        return line;
    };
    // Cut readings that reach past that word (left parts beside a hand end
    // earlier and do not count).
    let reaching = cut_ends
        .iter()
        .filter(|end| !hashes[..=at].contains(end))
        .count();
    if votes < reaching.max(1) + 1 || votes < 2 {
        return line;
    }
    let readings = readings.into_owned();
    let mut tallies = Vec::with_capacity(at + 1);
    line.extend_tallies(&mut tallies, 0..at + 1);
    Line::new(
        Origin {
            source: line.source,
            index: line.index,
            confidence: line.confidence,
            layout_suspect: line.layout_suspect,
            cut_start: line.cut_start,
            cut_end: false,
            hole: line.hole,
            readings,
        },
        Cow::Owned(line.words[..=at].to_vec()),
        tallies,
    )
}

/// Most passes of [`absorb_pieces`].
const PIECE_PASSES: usize = 4;

/// Lines around a cut line searched for the full line it is a piece of
/// (see [`absorb_pieces`]).
const PIECE_NEIGHBORS: usize = 3;

/// Whether the normalized words `piece` read in order inside `whole`, all of
/// them for up to two words, all but a quarter (at least one) for more.
fn read_inside(piece: &[String], whole: &[String]) -> bool {
    // A lone digit is a footnote marker or a stray mark, not text.
    let piece: Vec<&String> = piece
        .iter()
        .filter(|word| !(word.len() == 1 && word.chars().all(|c| c.is_ascii_digit())))
        .collect();
    if piece.is_empty() {
        return false;
    }
    // The same word, or one read with a mark glued on ("society1").
    let same = |a: &String, b: &String| {
        a == b
            || (a.len().min(b.len()) >= 3
                && (a.starts_with(b.as_str()) || b.starts_with(a.as_str())))
    };
    let allowed = if piece.len() <= 2 {
        0
    } else {
        (piece.len() / 4).max(1)
    };
    let mut at = 0;
    let mut misses = 0;
    for word in &piece {
        if let Some(found) = whole[at..].iter().position(|other| same(other, word)) {
            at += found + 1;
        } else {
            misses += 1;
        }
    }
    misses <= allowed && misses < piece.len()
}

/// Folds pieces that stayed separate into the full line they belong to: a
/// fused line cut at an end (or uncut, of at least three words, inside a
/// line more than twice as long) whose words read in order inside an uncut
/// line at most [`PIECE_NEIGHBORS`] lines away (see [`read_inside`]) is that
/// line's left or right part, which another shot read whole (a part beside
/// a hand that no alignment could pair, or two parts of different lines
/// joined on a curled page). Its readings move to the full line.
fn absorb_pieces(mut lines: Vec<FusedLine>) -> Vec<FusedLine> {
    // Only pages with cut lines (hands, crops) have pieces.
    if !lines.iter().any(|line| line.cut_start || line.cut_end) {
        return lines;
    }
    let words: Vec<Vec<String>> = lines
        .iter()
        .map(|line| crate::text::normalized_words(&line.text))
        .collect();
    let mut into: Vec<Option<usize>> = vec![None; lines.len()];
    for (index, line) in lines.iter().enumerate() {
        let cut = line.cut_start || line.cut_end;
        // An uncut line is a piece only when it is clearly part of a much
        // longer line (two parts joined across a hand, misread in places).
        if words[index].is_empty() || (!cut && words[index].len() < 3) {
            continue;
        }
        let from = index.saturating_sub(PIECE_NEIGHBORS);
        let to = (index + PIECE_NEIGHBORS).min(lines.len() - 1);
        into[index] = (from..=to)
            .filter(|&other| other != index)
            .filter(|&other| {
                let whole = &lines[other];
                !whole.cut_start
                    && !whole.cut_end
                    && words[other].len() > words[index].len() * if cut { 1 } else { 2 }
                    && read_inside(&words[index], &words[other])
            })
            .min_by_key(|&other| other.abs_diff(index));
    }
    if into.iter().all(Option::is_none) {
        return lines;
    }
    for index in 0..lines.len() {
        if let Some(target) = into[index] {
            let moved = std::mem::take(&mut lines[index].readings);
            let readings = &mut lines[target].readings;
            readings.extend(moved);
            readings.sort_unstable();
            readings.dedup();
        }
    }
    lines
        .into_iter()
        .zip(into)
        .filter_map(|(line, into)| into.is_none().then_some(line))
        .collect()
}

/// Most words of a cut line [`drop_fragment_lines`] may drop.
pub const FRAGMENT_MAX_WORDS: usize = 2;

/// Drops fragments a hand left as lines of their own: a fused line read by a
/// single shot, cut at an end, of at most [`FRAGMENT_MAX_WORDS`] words, all
/// of which the line before or after it has (OCR split a word or two at the
/// hand's edge off the line it belongs to, which other shots read whole).
fn drop_fragment_lines(lines: Vec<FusedLine>) -> Vec<FusedLine> {
    let words = |line: &FusedLine| crate::text::normalized_words(&line.text);
    let keep: Vec<bool> = (0..lines.len())
        .map(|index| {
            let line = &lines[index];
            if line.readings.len() != 1 || !(line.cut_start || line.cut_end) {
                return true;
            }
            let own = words(line);
            if own.is_empty() || own.len() > FRAGMENT_MAX_WORDS {
                return true;
            }
            let inside = |other: Option<&FusedLine>| {
                other.is_some_and(|other| {
                    other.readings.len() > 1 && {
                        let theirs = words(other);
                        own.iter().all(|word| theirs.contains(word))
                    }
                })
            };
            let before = index.checked_sub(1).and_then(|i| lines.get(i));
            !(inside(before) || inside(lines.get(index + 1)))
        })
        .collect();
    if keep.iter().all(|keep| *keep) {
        return lines;
    }
    lines
        .into_iter()
        .zip(keep)
        .filter_map(|(line, keep)| keep.then_some(line))
        .collect()
}

/// Shots that must read a line exactly as fused (and confidently) for it to
/// count as read correctly whatever its words look like.
pub const CONSENSUS_SHOTS: usize = 3;

/// Shots that suffice for [`confirmed`] when the line is fairly plausible
/// (badness at most [`CONSENSUS_MAX_BADNESS`]).
pub const CONSENSUS_PLAUSIBLE_SHOTS: usize = 2;

/// Most badness ([`bocr_lexicon::LineAssessment::badness`]) of a line two
/// agreeing shots confirm (names, a footnote digit: yes; junk: no).
pub const CONSENSUS_MAX_BADNESS: f32 = 0.35;

/// Least line confidence (0-100) of a shot's reading to count towards
/// consensus.
pub const CONSENSUS_MIN_CONFIDENCE: f32 = 70.0;

/// Whether shots independently confirm a suspect fused `line`: at least
/// [`CONSENSUS_SHOTS`] shot readings of it — or [`CONSENSUS_PLAUSIBLE_SHOTS`]
/// when the line is fairly plausible (`assessment`) — read the same
/// normalized words (one word may be a character or two off), with
/// confidence at
/// least [`CONSENSUS_MIN_CONFIDENCE`], not layout-suspect and not cut (see
/// [`same_reading`]).
///
/// Lexical plausibility flags rare names ("Nazianzus") and footnote digits
/// on correct text; shots read independently rarely agree on the same
/// misreading, and the plausibility bound for two keeps two shots that
/// share a cause (the same curl) from confirming junk.
fn confirmed(
    line: &Line<'_>,
    assessment: &bocr_lexicon::LineAssessment,
    members: &[&Observation],
) -> bool {
    let needed = if assessment.badness <= CONSENSUS_MAX_BADNESS {
        CONSENSUS_PLAUSIBLE_SHOTS
    } else {
        CONSENSUS_SHOTS
    };
    if line.cut() || line.readings.len() < needed {
        return false;
    }
    // Cheap bound first: agreeing shots voted for every word but at most
    // one (the word they may read a character or two off).
    let weak = (0..line.words.len())
        .filter(|&index| usize::from(line.votes(index)) < needed)
        .count();
    if weak > 1 {
        return false;
    }
    let readings = line.readings();
    let fused: Vec<u64> = line.hashes().iter().copied().filter(|h| *h != 0).collect();
    let agreeing = readings
        .iter()
        .filter_map(|reading| {
            let shot = members.iter().find(|o| o.id == reading.observation)?;
            shot.body.get(usize::try_from(reading.line).ok()?)
        })
        .filter(|read| {
            read.confidence >= CONSENSUS_MIN_CONFIDENCE
                && !read.layout_suspect
                && !read.cut_start
                && !read.cut_end
        })
        .filter(|read| same_reading(read, &fused, &line.words))
        .count();
    agreeing >= needed
}

/// Whether a shot's reading `read` of a line has the same normalized words
/// as the fused line (`hashes`: its words' non-zero normalized hashes;
/// `words`: its words), all but one word identical and that one at most two
/// characters off.
fn same_reading(read: &OcrLine, hashes: &[u64], words: &[OcrWord]) -> bool {
    let read_words: Vec<(&OcrWord, u64)> = read
        .words
        .iter()
        .filter_map(|word| Some((word, token_hash(&word.text)?)))
        .collect();
    if read_words.len() != hashes.len() {
        return false;
    }
    let mut differing = read_words
        .iter()
        .zip(hashes)
        .enumerate()
        .filter(|(_, ((_, a), b))| a != *b);
    match (differing.next(), differing.next()) {
        (None, _) => true,
        (Some((index, ((word, _), _))), None) => {
            let fused: Vec<&OcrWord> = words
                .iter()
                .filter(|word| token_hash(&word.text).is_some())
                .collect();
            fused.get(index).is_some_and(|other| {
                let length = word.text.chars().count().max(other.text.chars().count());
                let same = crate::text::edit_similarity(&word.text, &other.text);
                (1.0 - same) * ratio(length, 1) <= 2.5
            })
        }
        _ => false,
    }
}

/// Drops lines a single shot read where at least [`ABSENT_MIN_SHOTS`] other
/// shots show there is no line: at the page's top or bottom, they saw the
/// place (inside their page image, not occluded, beyond their own first or
/// last line) and read nothing there (margin text such as a running footer
/// one shot took for body text); inside the page, for a suspect or cut line
/// (a garbled extra line from a curl or hand), they read the lines on
/// either side less than [`INTERIOR_ROOM`] pitches apart, the place not
/// occluded. Shots of unknown page size give no evidence.
fn drop_margin_lines(lines: Vec<FusedLine>, members: &[&Observation]) -> Vec<FusedLine> {
    // The one shot a line was read from, if only one.
    let only = |line: &FusedLine| {
        let first = line.readings.first()?.observation;
        line.readings
            .iter()
            .all(|reading| reading.observation == first)
            .then_some(first)
    };
    if members.len() <= ABSENT_MIN_SHOTS || lines.iter().all(|line| only(line).is_none()) {
        return lines;
    }
    let frames: Vec<Frame<'_>> = members
        .iter()
        .filter_map(|observation| Frame::new(observation, &lines))
        .collect();
    if frames.len() <= ABSENT_MIN_SHOTS {
        return lines;
    }
    let keep: Vec<bool> = lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let Some(source) = only(line) else {
                return true;
            };
            let u = ratio(index, 1);
            let doubtful = line.suspect || line.cut_start || line.cut_end;
            let absent = frames
                .iter()
                .filter(|frame| frame.observation.id != source)
                .filter(|frame| {
                    let (first, last) = frame.read_range();
                    let seen = |points: &[(f32, f32)]| {
                        points
                            .iter()
                            .all(|&(u, v)| frame.sight(u, v) == Sight::Seen)
                    };
                    if u < first || u > last {
                        return seen(&[
                            (u, 0.1),
                            (u, 0.5),
                            (u, 0.9),
                            (u - 0.5, 0.5),
                            (u + 0.5, 0.5),
                        ]);
                    }
                    // Inside: the shot read the nearest lines above and
                    // below one line apart, with no room for this one (or
                    // the other lines between them) in between.
                    doubtful
                        && frame.around(u).is_some_and(|((_, above), (_, below))| {
                            below - above < INTERIOR_ROOM * frame.pitch()
                        })
                        && seen(&[(u, 0.5)])
                })
                .count();
            absent < ABSENT_MIN_SHOTS
        })
        .collect();
    if keep.iter().all(|keep| *keep) {
        return lines;
    }
    log::debug!(
        "ordering.fuse_margin_lines dropped={}",
        keep.iter().filter(|keep| !**keep).count()
    );
    lines
        .into_iter()
        .zip(keep)
        .filter_map(|(line, keep)| keep.then_some(line))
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
            pipeline_version: 0,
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

    /// One line read by `words` (text, confidence), optionally
    /// layout-suspect.
    fn scored_line(words: &[(&str, f32)], layout_suspect: bool) -> OcrLine {
        let mut out = line("", 0.0);
        out.words = words
            .iter()
            .map(|(text, confidence)| OcrWord {
                text: (*text).to_owned(),
                confidence: *confidence,
                bbox: BBox::default(),
            })
            .collect();
        out.confidence = words.iter().map(|(_, c)| *c).sum::<f32>() / ratio(words.len().max(1), 1);
        out.layout_suspect = layout_suspect;
        out
    }

    /// Real-device case (page 5 of a recorded book): a garbled reading splits
    /// one word into several tokens ("fhe J nities" for "opportunities", "ll
    /// wheal" for "practical"). Counting tokens made the garbled start look
    /// like the longer (uncut) one and replaced the word every other shot
    /// read; it must never win, whatever the shot order or base.
    #[test]
    fn garbled_tokens_never_replace_a_clean_word() {
        const FIRST: &str = "opportunities for the Christian Church. The Emperor Constantine, in";
        const SECOND: &str =
            "practical problems arising for Christian life in a pagan society were the";
        let clean = |id: i64, quality: f32| obs(id, quality, &[(FIRST, 92.0), (SECOND, 95.0)]);
        let mut garbled_start = clean(5, 0.58);
        garbled_start.body[0] = scored_line(
            &[
                ("fhe", 56.0),
                ("J", 43.0),
                ("nities", 84.0),
                ("for", 95.0),
                ("the", 93.0),
                ("Chnstian", 75.0),
                ("Church.", 90.0),
                ("The", 95.0),
                ("Emperor", 93.0),
                ("Constantine.", 90.0),
                ("in", 95.0),
            ],
            true,
        );
        let mut garbled_second = clean(6, 0.33);
        garbled_second.body[1] = scored_line(
            &[
                ("ll", 28.0),
                ("wheal", 60.0),
                ("problems", 92.0),
                ("arising", 73.0),
                ("tor", 82.0),
                ("Christian", 90.0),
                ("life", 90.0),
                ("in", 90.0),
                ("a", 90.0),
                ("pagan", 90.0),
                ("society", 90.0),
                ("were", 90.0),
                ("the", 90.0),
            ],
            false,
        );
        let shots = [
            clean(1, 0.78),
            clean(2, 0.8),
            clean(4, 0.82),
            garbled_start,
            garbled_second,
        ];
        let all: Vec<&Observation> = shots.iter().collect();
        for base in [4, 1, 5, 6] {
            assert_eq!(texts(&fuse(&all, base)), [FIRST, SECOND], "base {base}");
        }
        // One clean shot against each garbled one, either as the base.
        for garbled in &shots[3..] {
            for base in [1, garbled.id] {
                assert_eq!(
                    texts(&fuse(&[&shots[0], garbled], base)),
                    [FIRST, SECOND],
                    "garbled {} base {base}",
                    garbled.id
                );
            }
        }
    }

    /// Two shots with a hand on opposite sides: the left part of a line (cut
    /// at its end) and the right part (cut at its start) join into the whole
    /// line, whether they share words or not; a line cut in both stays cut.
    #[test]
    fn hand_cut_parts_join_into_whole_lines() {
        let cut = |text: &str, start: bool, end: bool| {
            let mut out = line(text, 90.0);
            out.cut_start = start;
            out.cut_end = end;
            out
        };
        let mut left = obs(1, 0.9, &[("the harbor was quiet that morning", 90.0)]);
        left.body = vec![
            line("the harbor was quiet that morning", 90.0),
            cut("and the boats lay still", false, true),
            cut("nobody spoke of", false, true),
            cut("came", false, true),
        ];
        let mut right = obs(2, 0.8, &[]);
        right.body = vec![
            line("the harbor was quiet that morning", 90.0),
            cut("lay still in the fog", true, false),
            cut("the storm again", true, false),
            cut("home", true, false),
        ];
        for base in [1, 2] {
            let fused = fuse(&[&left, &right], base);
            assert_eq!(
                texts(&fused),
                [
                    "the harbor was quiet that morning",
                    "and the boats lay still in the fog",
                    "nobody spoke of the storm again",
                    "came home"
                ],
                "base {base}"
            );
            assert!(fused.iter().all(|l| !l.cut_start && !l.cut_end));
            assert_eq!(
                fused[1].readings,
                [
                    LineRef {
                        observation: 1,
                        line: 1
                    },
                    LineRef {
                        observation: 2,
                        line: 1
                    }
                ]
            );
        }
        // Both shots have the hand on the left: the start stays unseen.
        let mut other = right.clone();
        other.id = 3;
        other.still_id = 3;
        let fused = fuse(&[&right, &other], 2);
        assert!(fused[1].cut_start && !fused[1].cut_end, "{fused:?}");
    }

    /// Text the lexicon flags is no longer suspect once enough shots read
    /// it the same: two when it is fairly plausible (a rare name, a
    /// footnote digit), three otherwise. One shot alone, two agreeing on
    /// junk, or layout-suspect readings confirm nothing.
    #[test]
    fn agreeing_shots_confirm_flagged_lines() {
        const FLAGGED: &str = "the keeper walked the long way home to tlie harbor at dusk again";
        const JUNK: &str = "tl1e rnorning carne s1owly ovcr tbe watcr aud";
        let lines = [(FLAGGED, 92.0), (JUNK, 85.0)];
        let shots: Vec<Observation> = (1..=3).map(|id| obs(id, 0.8, &lines)).collect();
        let alone = fuse(&[&shots[0]], 1);
        assert!(alone[0].suspect && alone[1].suspect, "{alone:?}");
        let two = fuse(&[&shots[0], &shots[1]], 1);
        assert_eq!(
            !two[0].suspect,
            alone[0].plausibility >= 1.0 - CONSENSUS_MAX_BADNESS
        );
        assert!(two[1].suspect, "junk confirmed by two shots: {two:?}");
        let three = fuse(&[&shots[0], &shots[1], &shots[2]], 1);
        assert!(!three[0].suspect && !three[1].suspect, "{three:?}");
        // Layout-suspect readings do not count.
        let mut curled = shots;
        for shot in &mut curled[1..] {
            shot.body[0].layout_suspect = true;
        }
        let refs: Vec<&Observation> = curled.iter().collect();
        assert!(fuse(&refs, 1)[0].suspect);
    }

    /// A hand over the middle of a tilted page: OCR reads each row's left
    /// and right parts as separate lines, the right parts three rows lower
    /// than their left parts (a plain row overlap would pair each left part
    /// with an earlier row's right part). The parts join their own row, so
    /// with a full shot the page fuses line for line.
    #[test]
    fn tilted_parts_join_their_own_row() {
        let rows: Vec<Vec<String>> = (0..8)
            .map(|r| {
                (0..10)
                    .map(|k| format!("w{r}x{k}harbor"))
                    .collect::<Vec<String>>()
            })
            .collect();
        let word = |text: &str, x: i32, y: i32| OcrWord {
            text: text.to_owned(),
            confidence: 90.0,
            bbox: BBox {
                left: x,
                top: y,
                right: x + 80,
                bottom: y + 30,
            },
        };
        // Slope 0.15: 100 px of x lowers the text by 15 px.
        let piece = |row: usize, range: std::ops::Range<usize>, start: bool, end: bool| {
            let y0 = 100 + i32::try_from(row).unwrap() * 40;
            let words: Vec<OcrWord> = range
                .map(|k| {
                    let x = 50 + i32::try_from(k).unwrap() * 100;
                    word(&rows[row][k], x, y0 + x * 15 / 100)
                })
                .collect();
            let mut out = line("", 90.0);
            out.bbox = BBox {
                left: words[0].bbox.left,
                top: words.iter().map(|w| w.bbox.top).min().unwrap(),
                right: words[words.len() - 1].bbox.right,
                bottom: words.iter().map(|w| w.bbox.bottom).max().unwrap(),
            };
            out.words = words;
            out.cut_start = start;
            out.cut_end = end;
            out
        };
        let mut hand = obs(1, 0.9, &[]);
        for row in 0..rows.len() {
            hand.body.push(piece(row, 0..4, false, true));
            hand.body.push(piece(row, 7..10, true, false));
        }
        let mut full = obs(2, 0.5, &[]);
        full.body = (0..rows.len())
            .map(|row| piece(row, 0..10, false, false))
            .collect();
        let truth: Vec<String> = rows.iter().map(|row| row.join(" ")).collect();
        for base in [1, 2] {
            let fused = fuse(&[&hand, &full], base);
            assert_eq!(texts(&fused), truth, "base {base}");
            assert!(fused.iter().all(|l| !l.cut_start && !l.cut_end));
        }
        // Alone, the hand shot keeps one line per row, each with its middle
        // unseen.
        let alone = fuse(&[&hand], 1);
        assert_eq!(alone.len(), rows.len());
        for (fused, row) in alone.iter().zip(&rows) {
            assert_eq!(
                fused.text,
                format!("{} {}", row[..4].join(" "), row[7..].join(" "))
            );
            assert!(fused.cut_end);
        }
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
