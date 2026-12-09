//! Page identity: text fingerprints, pairwise same-page evidence and
//! clustering of observations into physical pages.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use bocr_ocr_models::{NumeralStyle, PageLabel};
use bocr_ordering_models::{Observation, ObservationId, SpreadSide};

use crate::text::{
    LSH_ROWS, containment, edit_similarity, fuzzy_equal, intersection, jaccard, minhash, mix64,
    normalized_words, ratio, shingles, token_hash, token_keys,
};

/// Pages with fewer 5-shingles than this (blank pages, illustrations, very
/// short chapter tails) are "short": text similarity is unreliable for them.
pub const MIN_SHINGLES: usize = 8;

/// Text similarity at or above which two observations are the same page.
pub const SAME_PAGE_SIMILARITY: f32 = 0.5;

/// Text similarity at or above which two observations with the same printed
/// label and a compatible header are the same page (tolerates bad shots).
pub const SAME_LABEL_SIMILARITY: f32 = 0.2;

/// Containment (`|A ∩ B| / min(|A|, |B|)`) at or above which a partial shot
/// (occluded or clipped) is the same page as a fuller one.
pub const SAME_PAGE_CONTAINMENT: f32 = 0.3;

/// Minimum 5-shingle Jaccard for the rescaled 3-shingle similarity to count:
/// books repeat short phrases (refrains, dialogue tags), so 3-shingle overlap
/// alone is not identity evidence.
pub const J3_ROUTE_MIN_J5: f32 = 0.25;

/// Corroboration a containment match needs when the labels do not agree:
/// 5-shingle Jaccard at least this, or 5-shingle containment at least
/// [`CONTAINMENT_STRONG_C5`].
pub const CONTAINMENT_MIN_J5: f32 = 0.15;

/// 5-shingle containment that corroborates a containment match by itself.
pub const CONTAINMENT_STRONG_C5: f32 = 0.6;

/// Printed-number confidence at or above which two different labels veto an
/// automatic merge (see [`LABEL_VETO_OVERRIDE_J5`]).
pub const LABEL_VETO_CONFIDENCE: f32 = 0.5;

/// Text overlap at which differing confident labels may still merge.
///
/// Applies to the 5-shingle Jaccard (for partial shots, twice this as
/// 5-shingle containment), and only when one label is an OCR digit confusion
/// of the other. Distinct pages of even very repetitive prose stay far below.
pub const LABEL_VETO_OVERRIDE_J5: f32 = 0.3;

/// Most unmatched words (OCR errors) between consecutive shared 3-grams of
/// an ordered overlap chain within one passage.
pub const RUN_MAX_GAP: usize = 2;

/// Words of a shared passage that identify the page (see [`Overlap`]):
/// about two and a half lines. Distinct pages of very repetitive prose (a
/// ten-phrase vocabulary, 60 pages) reach 17.
pub const RUN_MIN_WORDS: usize = 24;

/// Matching words of chained same lines that identify the page (see
/// [`Overlap`]): e.g. left and right crops sharing ~3 words on each of 12
/// lines. Distinct pages of very repetitive prose (60 pages) reach 26.
pub const RUN_MIN_LINE_WORDS: usize = 36;

/// Words of an edge-to-edge passage (see [`Overlap::edge_words`]) that
/// identify the page: about one clean line plus OCR-damaged neighbors.
pub const RUN_MIN_EDGE_WORDS: usize = 10;

/// Lines from an observation's first or last line within which a passage
/// still counts as reaching that edge (the line at a crop edge is often
/// unreadable).
pub const RUN_EDGE_LINES: usize = 1;

/// Matching words per line of the shorter observation (in tenths) that
/// identify a short page by chained same lines (see
/// [`Overlap::line_words_needed`]).
pub const RUN_LINE_WORDS_PER_LINE: usize = 20;

/// Fewest matching words of chained same lines that identify a page.
pub const RUN_MIN_SHORT_LINE_WORDS: usize = 16;

/// Minimum chained same lines for line evidence.
pub const RUN_MIN_LINES: usize = 4;

/// Shared word 3-shingles below which no ordered overlap is computed (it
/// could not reach the thresholds).
const RUN_MIN_SHARED_SHINGLES: usize = 1;

/// Lines of other text that make shared text a passage two pages share.
///
/// When both observations have this many lines right before (or after)
/// their shared lines, it is not an overlap of two shots (see [`Overlap`]),
/// unless at least half of those line pairs read alike (noisy readings of
/// the same lines).
pub const RUN_DIVERGE_LINES: usize = 4;

/// Most lines between consecutive same-line pairs of an ordered overlap
/// chain, on each side.
pub const RUN_MAX_LINE_SKIP: usize = 3;

/// Minimum shingles on the smaller side for the containment rule.
const CONTAINMENT_MIN_SHINGLES: usize = 20;

/// Minimum printed-number confidence for the label rules.
const LABEL_RULE_MIN_CONFIDENCE: f32 = 0.3;

/// `J3` divisor in [`Fingerprint::similarity`].
const J3_SCALE: f32 = 0.6;

/// Minimum normalized header similarity for headers to be "compatible".
const HEADER_COMPATIBLE: f32 = 0.6;

/// One in this many 5-shingles (by hash) is indexed for containment
/// candidates.
const SHINGLE_SAMPLE: u64 = 4;

/// 3-shingle sampling rate of [`Fingerprint::sample3`].
const SHINGLE3_SAMPLE: u64 = 2;

/// Following captures (by sequence number) compared with each capture as
/// candidates, whatever their shingle overlap.
const CAPTURE_WINDOW: usize = 4;

/// Largest LSH bucket / label group expanded into candidate pairs (larger
/// ones are boilerplate and would be quadratic).
const MAX_BUCKET: usize = 64;

/// Text fingerprint of one observation, reusable across many comparisons
/// (e.g. cached per observation for live duplicate checks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fingerprint {
    /// Observation id.
    pub id: ObservationId,
    /// Capture sequence number.
    pub seq: u64,
    /// Still the observation was cut from.
    pub still_id: i64,
    /// Spread side.
    pub side: SpreadSide,
    /// Sorted hashes of word 5-shingles of the normalized body.
    pub shingles5: Vec<u64>,
    /// Sorted hashes of word 3-shingles (more robust to OCR noise).
    pub shingles3: Vec<u64>,
    /// The 3-shingles whose hash is even (cheap overlap check for
    /// capture-adjacent candidates).
    pub sample3: Vec<u64>,
    /// MinHash signature of `shingles3` (empty for short pages), used for
    /// LSH candidate generation. 3-shingles survive OCR noise better than
    /// 5-shingles, so noisy shots of one page still collide in some band.
    pub minhash: Vec<u64>,
    /// Printed label and its confidence (scaled to 0-1000 to stay `Eq`).
    pub label: Option<(PageLabel, u16)>,
    /// Normalized running header.
    pub header: Option<String>,
    /// Normalized word hashes of the body, in reading order.
    pub words: Vec<u64>,
    /// Typo-tolerant keys of `words`: normalized length and hashes of each
    /// half, so one substituted character still matches.
    pub fuzzy: Vec<u64>,
    /// Index into `words` where each body line starts, plus `words.len()`.
    pub line_starts: Vec<u32>,
    /// Normalized hash of each body word (`OcrWord`, all lines in order; 0:
    /// no letters or digits), as fusion keys words.
    pub word_hashes: Vec<u64>,
    /// Per body line: whether it is cut at its start or end (part of it hidden
    /// by a hand or the frame edge), so its words say little about what the
    /// line holds.
    pub cut: Vec<bool>,
    /// Per body line: whether it was read unreliably — cut, or with line
    /// confidence below [`NOISY_LINE_CONFIDENCE`] (a hand's shadow, a curl,
    /// blur) — so that a misread third of its words is expected.
    pub noisy: Vec<bool>,
    /// Whether the shot is mostly unreadable ([`is_unreadable`]); its printed
    /// number is then ignored (`label` is `None`).
    pub unreadable: bool,
    /// Per entry of `words`: whether the word was read with confidence below
    /// [`UNSURE_WORD_CONFIDENCE`] (likely misread).
    pub unsure: Vec<bool>,
    /// Position indexes for [`Fingerprint::ordered_overlap`], built on first
    /// use (most pairs are decided without them).
    order: OnceLock<OrderIndex>,
}

/// Position indexes of a fingerprint's words.
#[derive(Clone, Debug, PartialEq, Eq)]
struct OrderIndex {
    /// Word 3-gram hashes with the position of their first word, sorted.
    grams: Vec<(u64, u32)>,
    /// Within-line word bigram hashes with their line and position in the
    /// line, sorted.
    bigrams: Vec<(u64, u32, u32)>,
}

impl OrderIndex {
    fn new(words: &[u64], line_starts: &[u32]) -> Self {
        let mut grams: Vec<(u64, u32)> = words
            .windows(3)
            .enumerate()
            .map(|(position, window)| {
                (
                    mix64(window[0] ^ window[1].rotate_left(21) ^ window[2].rotate_left(42)),
                    u32::try_from(position).unwrap_or(u32::MAX),
                )
            })
            .collect();
        grams.sort_unstable();
        let mut bigrams: Vec<(u64, u32, u32)> = Vec::new();
        for (index, bounds) in line_starts.windows(2).enumerate() {
            let start = usize::try_from(bounds[0]).unwrap_or(usize::MAX);
            let end = usize::try_from(bounds[1]).unwrap_or(usize::MAX);
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            for (position, pair) in words[start..end].windows(2).enumerate() {
                bigrams.push((
                    bigram(pair[0], pair[1]),
                    index,
                    u32::try_from(position).unwrap_or(u32::MAX),
                ));
            }
        }
        bigrams.sort_unstable();
        Self { grams, bigrams }
    }
}

const fn bigram(a: u64, b: u64) -> u64 {
    mix64(a ^ b.rotate_left(29) ^ 0x6a09_e667_f3bc_c909)
}

impl Fingerprint {
    /// Computes the fingerprint of `observation`.
    #[must_use]
    pub fn new(observation: &Observation) -> Self {
        let unreadable = is_unreadable(observation);
        let count: usize = observation.body.iter().map(|line| line.words.len()).sum();
        let mut words: Vec<u64> = Vec::with_capacity(count);
        let mut fuzzy: Vec<u64> = Vec::with_capacity(count);
        let mut word_hashes: Vec<u64> = Vec::with_capacity(count);
        let mut unsure: Vec<bool> = Vec::with_capacity(count);
        let mut line_starts: Vec<u32> = Vec::with_capacity(observation.body.len() + 1);
        line_starts.push(0);
        for line in &observation.body {
            for word in &line.words {
                let text = word.text.as_str();
                // One token (the usual case): its hash is the word's.
                if text.is_ascii() && !text.bytes().any(|b| b.is_ascii_whitespace()) {
                    let keys = token_keys(text);
                    if let Some((hash, key)) = keys {
                        words.push(hash);
                        fuzzy.push(key);
                        unsure.push(word.confidence < UNSURE_WORD_CONFIDENCE);
                    }
                    word_hashes.push(keys.map_or(0, |(hash, _)| hash));
                    continue;
                }
                let mut tokens = 0;
                for token in text.split_whitespace() {
                    if let Some((hash, key)) = token_keys(token) {
                        words.push(hash);
                        fuzzy.push(key);
                        unsure.push(word.confidence < UNSURE_WORD_CONFIDENCE);
                    }
                    tokens += 1;
                }
                word_hashes.push(if tokens == 1 && !text.is_empty() {
                    token_hash(text.trim()).unwrap_or(0)
                } else {
                    token_hash(text).unwrap_or(0)
                });
            }
            line_starts.push(u32::try_from(words.len()).unwrap_or(u32::MAX));
        }
        let shingles5 = shingles(&words, 5);
        let shingles3 = shingles(&words, 3);
        let sample3 = shingles3
            .iter()
            .copied()
            .filter(|shingle| shingle % SHINGLE3_SAMPLE == 0)
            .collect();
        let minhash = if shingles5.len() < MIN_SHINGLES {
            Vec::new()
        } else {
            minhash(&shingles3)
        };
        let header = observation
            .header_text
            .as_deref()
            .map(|header| normalized_words(header).join(" "))
            .filter(|header| !header.is_empty());
        Self {
            cut: observation
                .body
                .iter()
                .map(|line| line.cut_start || line.cut_end)
                .collect(),
            noisy: observation
                .body
                .iter()
                .map(|line| {
                    line.cut_start || line.cut_end || line.confidence < NOISY_LINE_CONFIDENCE
                })
                .collect(),
            id: observation.id,
            seq: observation.seq,
            still_id: observation.still_id,
            side: observation.side,
            shingles5,
            shingles3,
            sample3,
            minhash,
            // A mostly unreadable shot's page number is no evidence either
            // (a smeared margin read as some digit).
            label: observation
                .printed_number
                .as_ref()
                .filter(|_| !unreadable)
                .map(|number| (number.label, confidence_milli(number.confidence))),
            unreadable,
            header,
            words,
            fuzzy,
            line_starts,
            word_hashes,
            unsure,
            order: OnceLock::new(),
        }
    }

    /// Whether the page has too little text for text similarity.
    #[must_use]
    pub const fn is_short(&self) -> bool {
        self.shingles5.len() < MIN_SHINGLES
    }

    /// Text similarity 0-1: `max(J5, min(1, J3 / 0.6))` where `J5`/`J3` are
    /// the exact Jaccard similarities of the word 5-/3-shingle sets. OCR noise
    /// destroys 5-shingles fast (one bad word kills five), so the 3-shingle
    /// Jaccard, rescaled so that `J3 = 0.3` counts like `J5 = 0.5`, keeps two
    /// noisy shots of one page together; different pages score near 0 on both.
    #[must_use]
    pub fn similarity(&self, other: &Self) -> f32 {
        jaccard(&self.shingles5, &other.shingles5)
            .max((jaccard(&self.shingles3, &other.shingles3) / J3_SCALE).min(1.0))
    }

    /// Exact Jaccard similarity of the word 5-shingle sets.
    #[must_use]
    pub fn jaccard5(&self, other: &Self) -> f32 {
        jaccard(&self.shingles5, &other.shingles5)
    }

    /// The printed label if it was read with at least
    /// [`LABEL_VETO_CONFIDENCE`].
    #[must_use]
    pub fn confident_label(&self) -> Option<PageLabel> {
        self.label_value()
            .filter(|(_, confidence)| *confidence >= LABEL_VETO_CONFIDENCE)
            .map(|(label, _)| label)
    }

    fn order(&self) -> &OrderIndex {
        self.order
            .get_or_init(|| OrderIndex::new(&self.words, &self.line_starts))
    }

    /// Order-aware overlap with `other`: the longest passage both contain
    /// and the longest run of consecutive lines whose words both share in
    /// order (see [`Overlap`]).
    #[must_use]
    pub fn ordered_overlap(&self, other: &Self) -> Overlap {
        ordered_overlap(self, other)
    }

    fn label_value(&self) -> Option<(PageLabel, f32)> {
        self.label
            .map(|(label, milli)| (label, f32::from(milli) / 1000.0))
    }
}

/// Order-aware text overlap of two observations, from the word 3-grams
/// they share (anchors).
///
/// Bag-of-shingles similarity misses small overlaps: a top crop and a bottom
/// crop of one page sharing three lines, or a left crop and a right crop
/// whose lines share only their middles. Both leave a long chain of anchors
/// in the same order, which is near-unique in a book; coincidental shared
/// phrases of different pages rarely chain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Overlap {
    /// Words of the longest shared passage: anchors in step on both sides,
    /// each at most [`RUN_MAX_GAP`] unmatched words (OCR errors) after the
    /// previous one, with line breaks at the same words on both sides.
    ///
    /// All measures are 0 when both observations go on with other lines for
    /// [`RUN_DIVERGE_LINES`] lines before or after their shared lines (a
    /// passage two pages share, not an overlap of two shots).
    pub words: usize,
    /// When the passage, extended by typo-tolerant word matches, runs from
    /// the start of one observation to the end of the other (within
    /// [`RUN_EDGE_LINES`] lines; a top and a bottom crop of one page), its
    /// extended length; else 0.
    pub edge_words: usize,
    /// Length of the longest chain of line pairs that read as the same
    /// line (one line starts, at its first or second word, inside the other
    /// and they agree from there on: identical lines, a cropped line inside
    /// the full one, or the left and right parts of one line), each pair at
    /// most [`RUN_MAX_LINE_SKIP`] lines
    /// after the previous one on both sides (lines too cut to compare or
    /// dropped by OCR are skipped), choosing the chain with the most
    /// matching words.
    pub lines: usize,
    /// Matching words of that chain's line pairs.
    pub line_words: usize,
    /// Body lines of the shorter of the two observations.
    pub shorter_lines: usize,
}

/// Most occurrences of one 3-gram per side used as chain anchors (very
/// common 3-grams carry no order evidence and would be quadratic).
const RUN_MAX_REPEATS: usize = 4;

/// Positions `(a, b)` of 3-grams shared by `a` and `b` (sorted by hash),
/// ordered by position in `a`.
fn anchors(a: &[(u64, u32)], b: &[(u64, u32)]) -> Vec<(u32, u32)> {
    let mut anchors = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                let hash = a[i].0;
                let end_a = i + a[i..].iter().take_while(|g| g.0 == hash).count();
                let end_b = j + b[j..].iter().take_while(|g| g.0 == hash).count();
                if end_a - i <= RUN_MAX_REPEATS && end_b - j <= RUN_MAX_REPEATS {
                    for x in &a[i..end_a] {
                        for y in &b[j..end_b] {
                            anchors.push((x.1, y.1));
                        }
                    }
                }
                (i, j) = (end_a, end_b);
            }
        }
    }
    anchors.sort_unstable();
    anchors
}

/// `(words, edge words)`: words of the longest passage of shared 3-grams in
/// step on both sides (each at most [`RUN_MAX_GAP`] unmatched words after
/// the previous one), and, when that passage (extended by fuzzy word
/// matches) runs from the start of one observation to the end of the other
/// (within [`RUN_EDGE_LINES`] lines) as whole lines, its extended length;
/// else 0. Both are 0 unless the passage's lines break at the same words on
/// both sides; `words` also needs at least one line break.
fn passage_words(a: &Fingerprint, b: &Fingerprint) -> (usize, usize) {
    let anchors = anchors(&a.order().grams, &b.order().grams);
    let in_step = u32::try_from(RUN_MAX_GAP).unwrap_or(u32::MAX) + 3;
    // Per anchor: (words, index of the chain's first anchor).
    let mut chain = vec![(0_u32, 0_usize); anchors.len()];
    let mut best = (0, 0, 0);
    for k in 0..anchors.len() {
        let (x, y) = anchors[k];
        let mut value = (3, k);
        for l in (0..k).rev() {
            let (px, py) = anchors[l];
            if px + in_step < x {
                break;
            }
            if px < x && py < y && x - px == y - py {
                let candidate = chain[l].0 + (x - px).min(3);
                if candidate > value.0 {
                    value = (candidate, chain[l].1);
                }
            }
        }
        chain[k] = value;
        if value.0 > best.0 {
            best = (value.0, value.1, k);
        }
    }
    if anchors.is_empty() {
        return (0, 0);
    }
    let (words, first, last) = best;
    let to_usize = |value: u32| usize::try_from(value).unwrap_or(usize::MAX);
    let (x0, y0) = (to_usize(anchors[first].0), to_usize(anchors[first].1));
    let (x1, y1) = (to_usize(anchors[last].0) + 3, to_usize(anchors[last].1) + 3);
    let (before, back) = extend(a, b, x0, y0, true);
    let (after, ahead) = extend(a, b, x1, y1, false);
    let (start_a, start_b, end_a, end_b) = (x0 - back, y0 - back, x1 + ahead, y1 + ahead);
    // The same physical lines break at the same words; a coincidental
    // passage of two different pages almost never does.
    let (agree, disagree) = line_breaks(a, b, start_a, start_b, end_a - start_a);
    if disagree > 0 {
        return (0, 0);
    }
    let edge = RUN_EDGE_LINES;
    let dovetails = |first: &Fingerprint, start: usize, second: &Fingerprint, end: usize| {
        line_of(first, start) <= edge
            && line_of(second, end.saturating_sub(1)) + edge + 1 >= line_count(second)
    };
    // Whole lines: the passage starts and ends at line boundaries (within
    // [`RUN_MAX_GAP`] words: damaged edge words) on both sides.
    let whole = |fp: &Fingerprint, start: usize, end: usize| {
        let first = fp.line_starts[line_of(fp, start)];
        let last = fp.line_starts[line_of(fp, end.saturating_sub(1)) + 1];
        let (start, end) = (
            u32::try_from(start).unwrap_or(u32::MAX),
            u32::try_from(end).unwrap_or(u32::MAX),
        );
        let gap = u32::try_from(RUN_MAX_GAP).unwrap_or(u32::MAX);
        start - first <= gap && last.saturating_sub(end) <= gap
    };
    let dovetail = whole(a, start_a, end_a)
        && whole(b, start_b, end_b)
        && (dovetails(a, start_a, b, end_b) || dovetails(b, start_b, a, end_a));
    let words = to_usize(words);
    // A passage within one line is only evidence as one whole line at the
    // edges (the single clean line two crops share).
    (
        if agree > 0 { words } else { 0 },
        if dovetail { words + before + after } else { 0 },
    )
}

/// Typo-tolerant word keys of body line `line`.
fn line_fuzzy(fp: &Fingerprint, line: usize) -> &[u64] {
    let start = usize::try_from(fp.line_starts[line]).unwrap_or(usize::MAX);
    let end = usize::try_from(fp.line_starts[line + 1]).unwrap_or(usize::MAX);
    &fp.fuzzy[start..end]
}

/// Whether `line` of `first` and `other` of `second` read alike: at least half the
/// words of the shorter one have a typo-tolerant match in the other (noisy
/// readings of one line, as opposed to different text). A line cut by a hand
/// or the frame edge on either side is no evidence of different text and
/// counts as alike (two hand shots of a page differ exactly there).
fn lines_alike(first: &Fingerprint, line: usize, second: &Fingerprint, other: usize) -> bool {
    if first.cut.get(line).copied().unwrap_or(false)
        || second.cut.get(other).copied().unwrap_or(false)
    {
        return true;
    }
    let (one, two) = (line_fuzzy(first, line), line_fuzzy(second, other));
    let (shorter, longer) = if one.len() <= two.len() {
        (one, two)
    } else {
        (two, one)
    };
    let matched = shorter
        .iter()
        .filter(|key| longer.iter().any(|other| fuzzy_equal(**key, *other)))
        .count();
    !shorter.is_empty() && matched * 2 >= shorter.len()
}

/// `(agreeing, disagreeing)` line breaks inside the passage of `length`
/// words starting at `x` in `a` and `y` in `b`: offsets where a line starts
/// in either.
fn line_breaks(
    a: &Fingerprint,
    b: &Fingerprint,
    x: usize,
    y: usize,
    length: usize,
) -> (usize, usize) {
    let starts = |fp: &Fingerprint, position: usize| {
        u32::try_from(position)
            .is_ok_and(|position| fp.line_starts.binary_search(&position).is_ok())
    };
    let (mut agree, mut disagree) = (0, 0);
    for t in 1..length {
        match (starts(a, x + t), starts(b, y + t)) {
            (true, true) => agree += 1,
            (false, false) => {}
            _ => disagree += 1,
        }
    }
    (agree, disagree)
}

const fn line_count(fp: &Fingerprint) -> usize {
    fp.line_starts.len().saturating_sub(1)
}

/// Body line of word `position`.
fn line_of(fp: &Fingerprint, position: usize) -> usize {
    let position = u32::try_from(position).unwrap_or(u32::MAX);
    fp.line_starts
        .partition_point(|start| *start <= position)
        .saturating_sub(1)
}

/// Fuzzy word matches along the diagonal through word `from_first` of
/// `first` and `from_second` of `second` (backwards from before them, or
/// forwards from them), until [`RUN_MAX_GAP`] + 1 consecutive
/// mismatches: a passage read with heavier OCR damage (e.g. a line cut by a
/// crop edge) on one side. Returns the matches and the words walked up to
/// the last match.
fn extend(
    first: &Fingerprint,
    second: &Fingerprint,
    from_first: usize,
    from_second: usize,
    backwards: bool,
) -> (usize, usize) {
    let (mut matched, mut misses, mut reach, mut step) = (0, 0, 0, 0);
    loop {
        let (one, other) = if backwards {
            if step >= from_first || step >= from_second {
                break;
            }
            (from_first - step - 1, from_second - step - 1)
        } else {
            if from_first + step >= first.fuzzy.len() || from_second + step >= second.fuzzy.len() {
                break;
            }
            (from_first + step, from_second + step)
        };
        if fuzzy_equal(first.fuzzy[one], second.fuzzy[other]) {
            matched += 1;
            misses = 0;
            reach = step + 1;
        } else {
            misses += 1;
            if misses > RUN_MAX_GAP {
                break;
            }
        }
        step += 1;
    }
    (matched, reach)
}

/// Word hashes of body line `line`.
fn line_words(fp: &Fingerprint, line: u32) -> &[u64] {
    line_unsure(fp, line).0
}

/// Word hashes of body line `line` and whether each was read unsure.
fn line_unsure(fp: &Fingerprint, line: u32) -> (&[u64], &[bool]) {
    let line = usize::try_from(line).unwrap_or(usize::MAX);
    let start = usize::try_from(fp.line_starts[line]).unwrap_or(usize::MAX);
    let end = usize::try_from(fp.line_starts[line + 1]).unwrap_or(usize::MAX);
    (
        &fp.words[start..end],
        fp.unsure.get(start..end).unwrap_or(&[]),
    )
}

/// Whether line `a` read from word `p` on equals line `b` read from word `s`
/// on until either line ends, with at most one mismatch (OCR error or a word
/// cut at a crop edge) over at least two matching words, or, when `noisy`
/// (either line was read unreliably, see [`Fingerprint::noisy`]), from
/// [`NOISY_TAIL_MATCHES`] matching words on, at least half the words
/// matching where every mismatch but one has an unsure word on either side
/// (a misread, not a different word). The lines come with their words'
/// unsure flags. Returns the matching words.
fn same_tail(
    (a, unsure_a): (&[u64], &[bool]),
    p: usize,
    (b, unsure_b): (&[u64], &[bool]),
    s: usize,
    noisy: bool,
) -> Option<u32> {
    let length = (a.len() - p).min(b.len() - s);
    let matches = (0..length).filter(|&t| a[p + t] == b[s + t]).count();
    let misread = |t: usize| {
        unsure_a.get(p + t).copied().unwrap_or(false)
            || unsure_b.get(s + t).copied().unwrap_or(false)
    };
    let tolerated = noisy
        && matches >= NOISY_TAIL_MATCHES
        && 2 * matches >= length
        && (0..length)
            .filter(|&t| a[p + t] != b[s + t] && !misread(t))
            .count()
            <= 1;
    let same =
        matches >= 2 && (matches + 1 >= length || tolerated) && (length > 2 || matches == length);
    same.then(|| u32::try_from(matches).unwrap_or(u32::MAX))
}

/// Line pairs `(line of a, line of b)` that read as the same line: `b`'s
/// line starts (at its first or second word, the first may be cut) inside
/// `a`'s line and both agree from there until one ends, or the same with
/// `a` and `b` swapped. Covers identical lines, a cropped line inside the
/// full line, and the left and right part of one line (they overlap in the
/// middle).
///
/// Returns `(line of a, line of b, matching words, orientation)` where the
/// orientation says which line starts inside the other (0: `b`'s, 1: `a`'s);
/// lines starting together count for both. A crop pair keeps one
/// orientation on every line, coincidences do not.
fn same_lines(a: &Fingerprint, b: &Fingerprint) -> Vec<(u32, u32, u32, u8)> {
    let mut pairs = Vec::new();
    for (from, into, swap) in [(b, a, false), (a, b, true)] {
        for line in 0..from.line_starts.len().saturating_sub(1) {
            let line = u32::try_from(line).unwrap_or(u32::MAX);
            let words = line_words(from, line);
            for s in 0..words.len().saturating_sub(1).min(2) {
                let hash = bigram(words[s], words[s + 1]);
                let bigrams = &into.order().bigrams;
                let first = bigrams.partition_point(|g| g.0 < hash);
                for &(_, other_line, p) in bigrams[first..]
                    .iter()
                    .take_while(|g| g.0 == hash)
                    .take(RUN_MAX_REPEATS)
                {
                    let other = line_unsure(into, other_line);
                    let own = line_unsure(from, line);
                    let is_noisy = |fp: &Fingerprint, line: u32| {
                        usize::try_from(line)
                            .ok()
                            .and_then(|line| fp.noisy.get(line))
                            .copied()
                            .unwrap_or(false)
                    };
                    let noisy = is_noisy(from, line) || is_noisy(into, other_line);
                    if let Some(matches) = same_tail(
                        other,
                        usize::try_from(p).unwrap_or(usize::MAX),
                        own,
                        s,
                        noisy,
                    ) {
                        let (i, j) = if swap {
                            (line, other_line)
                        } else {
                            (other_line, line)
                        };
                        let together = p <= 1 && s <= 1;
                        for orientation in [0, 1] {
                            if together || orientation == u8::from(swap) {
                                pairs.push((i, j, matches, orientation));
                            }
                        }
                    }
                }
            }
        }
    }
    // One entry per line pair and orientation: the longest agreement.
    pairs.sort_unstable_by(|x, y| (x.3, x.0, x.1, y.2).cmp(&(y.3, y.0, y.1, x.2)));
    pairs.dedup_by_key(|pair| (pair.3, pair.0, pair.1));
    pairs
}

/// Matching words of a partial same-line pair that continues two shots'
/// shared text past their best chain (see [`Overlap`]'s divergence veto).
const RUN_PAIRED_WORDS: u32 = 3;

/// Share of a shot's body lines that must be unreadable for the shot to be
/// mostly unreadable (see [`is_unreadable`]).
pub const UNREADABLE_SHARE: f32 = 0.35;

/// Badness ([`bocr_lexicon::LineAssessment::badness`]) above which a line is
/// unreadable (mostly garbage, not one damaged word or a rare name).
pub const UNREADABLE_LINE_BADNESS: f32 = 0.3;

/// Fewest body lines of a mostly unreadable shot: shots with fewer (blank
/// pages, illustrations, a heading) never are.
pub const UNREADABLE_MIN_LINES: usize = 6;

/// Printed-number confidence that keeps a shot from being mostly
/// unreadable (a page whose number was read with certainty is a page).
pub const UNREADABLE_LABEL_CONFIDENCE: f32 = 0.9;

/// Line confidence (0-100) at or above which a line counts as readable
/// without checking its words.
const READABLE_LINE_CONFIDENCE: f32 = 70.0;

/// Whether `observation` is mostly unreadable (heavy smear, blur or curl).
///
/// A shot with fewer than [`UNREADABLE_MIN_LINES`] body lines is unreadable
/// when none of them reads plausibly and it has no page number (a stray shot
/// of the table, or a blank page nothing could place). Otherwise it is with
/// at least [`UNREADABLE_MIN_LINES`] body lines, at least
/// [`UNREADABLE_SHARE`] of them unreadable — read below
/// [`READABLE_LINE_CONFIDENCE`] and mostly garbage (badness by
/// [`bocr_lexicon::assess_line`] above [`UNREADABLE_LINE_BADNESS`]; a line
/// with one damaged word or a rare name is readable; layout problems such
/// as holes beside a hand are not garbage) — and no page number read with confidence
/// [`UNREADABLE_LABEL_CONFIDENCE`]. Lines cut by a hand are not
/// unreadable: hand shots of a page are normal.
///
/// Such a shot never makes a page of its own: it joins a page by its text,
/// or [`crate::solve`] sets it aside (`OrderedBook::unplaced`).
#[must_use]
pub fn is_unreadable(observation: &Observation) -> bool {
    let lines = observation.body.len();
    if observation
        .printed_number
        .as_ref()
        .is_some_and(|number| number.confidence >= UNREADABLE_LABEL_CONFIDENCE)
    {
        return false;
    }
    if lines < UNREADABLE_MIN_LINES {
        // Not one readable line and no page number: a stray shot (the table
        // or floor, seen while turning a page) or a page nothing could place;
        // as a page it would only add an empty "page" to the book.
        return !observation.body.iter().any(|line| {
            line.confidence >= READABLE_LINE_CONFIDENCE
                && bocr_lexicon::assess_line(
                    line.words
                        .iter()
                        .map(|word| (word.text.as_str(), word.confidence)),
                )
                .badness
                    <= UNREADABLE_LINE_BADNESS
        });
    }
    // Bad lines needed; lines read confidently and not layout-suspect are
    // readable without assessing their words (cheap check first).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )] // Small line counts.
    let needed = (lines as f32 * UNREADABLE_SHARE).ceil() as usize;
    let candidates: Vec<&bocr_ocr_models::OcrLine> = observation
        .body
        .iter()
        .filter(|line| line.confidence < READABLE_LINE_CONFIDENCE)
        .collect();
    if candidates.len() < needed {
        return false;
    }
    let mut bad = 0;
    for (index, line) in candidates.iter().enumerate() {
        let unreadable = bocr_lexicon::assess_line(
            line.words
                .iter()
                .map(|word| (word.text.as_str(), word.confidence)),
        )
        .badness
            > UNREADABLE_LINE_BADNESS;
        bad += usize::from(unreadable);
        if bad >= needed {
            return true;
        }
        if bad + (candidates.len() - index - 1) < needed {
            return false;
        }
    }
    false
}

/// Word confidence (0-100) below which a word counts as unsure (see
/// [`Fingerprint::unsure`]).
pub const UNSURE_WORD_CONFIDENCE: f32 = 60.0;

/// Line confidence (0-100) below which a line counts as read unreliably
/// (see [`Fingerprint::noisy`]).
pub const NOISY_LINE_CONFIDENCE: f32 = 75.0;

/// Matching words from which [`same_tail`] tolerates a third of the words
/// misread.
const NOISY_TAIL_MATCHES: usize = 4;

/// Lines of at most this many words do not count when spacing same-line
/// pairs (see [`line_ranks`]).
const FRAGMENT_LINE_WORDS: u32 = 2;

/// Per body line, the number of lines before it with more than
/// [`FRAGMENT_LINE_WORDS`] words. Fragments (a word or two OCR reads as a
/// line of its own beside a hand, a stray mark) then do not stretch the
/// spacing between the real lines two shots share.
fn line_ranks(fp: &Fingerprint) -> Vec<u32> {
    let mut rank = 0;
    fp.line_starts
        .windows(2)
        .map(|bounds| {
            let current = rank;
            if bounds[1] - bounds[0] > FRAGMENT_LINE_WORDS {
                rank += 1;
            }
            current
        })
        .collect()
}

/// Best chain of same-line pairs of one orientation, consecutive pairs at
/// most [`RUN_MAX_LINE_SKIP`] lines apart on both sides with the same
/// spacing within one line (lines counted by `ranks` of `a` and `b`, see
/// [`line_ranks`]): `(pairs, matching words)` of the chain with the most
/// matching words. `pairs` are sorted by orientation, then line.
fn line_chain(pairs: &[(u32, u32, u32, u8)], ranks: (&[u32], &[u32])) -> LineChain {
    let skip = u32::try_from(RUN_MAX_LINE_SKIP).unwrap_or(u32::MAX);
    let rank = |line: u32, of: &[u32]| {
        usize::try_from(line)
            .ok()
            .and_then(|line| of.get(line))
            .copied()
            .unwrap_or(line)
    };
    let pairs_ranked: Vec<(u32, u32)> = pairs
        .iter()
        .map(|&(i, j, _, _)| (rank(i, ranks.0), rank(j, ranks.1)))
        .collect();
    // Per pair: (matching words, pairs, index of the chain's first pair).
    let mut chain = vec![(0_u32, 0_u32, 0_usize); pairs.len()];
    let mut best: Option<(u32, u32, usize, usize)> = None;
    for k in 0..pairs.len() {
        let (line_a, line_b, matches, orientation) = pairs[k];
        let (i, j) = pairs_ranked[k];
        let mut value = (matches, 1, k);
        for l in (0..k).rev() {
            let (before_a, before_b, _, previous) = pairs[l];
            let (pi, pj) = pairs_ranked[l];
            if previous != orientation || pi + skip < i {
                break;
            }
            if before_a < line_a
                && before_b < line_b
                && pi <= i
                && pj <= j
                && j - pj <= skip
                && (i - pi).abs_diff(j - pj) <= 1
            {
                let candidate = (chain[l].0 + matches, chain[l].1 + 1, chain[l].2);
                if (candidate.0, candidate.1) > (value.0, value.1) {
                    value = candidate;
                }
            }
        }
        chain[k] = value;
        if best.is_none_or(|b| (value.0, value.1) > (b.0, b.1)) {
            best = Some((value.0, value.1, value.2, k));
        }
    }
    best.map_or_else(LineChain::default, |(words, count, first, last)| {
        let line = |value: u32| usize::try_from(value).unwrap_or(usize::MAX);
        LineChain {
            lines: line(count),
            words: line(words),
            first: (line(pairs[first].0), line(pairs[first].1)),
            last: (line(pairs[last].0), line(pairs[last].1)),
        }
    })
}

/// The best chain of same-line pairs: its length, matching words and first
/// and last line pairs.
#[derive(Clone, Copy, Debug, Default)]
struct LineChain {
    lines: usize,
    words: usize,
    first: (usize, usize),
    last: (usize, usize),
}

impl Overlap {
    /// Matching words of chained same lines needed: [`RUN_MIN_LINE_WORDS`],
    /// or [`RUN_LINE_WORDS_PER_LINE`] per line of the shorter observation
    /// when that is less (short pages), but at least
    /// [`RUN_MIN_SHORT_LINE_WORDS`].
    #[must_use]
    pub fn line_words_needed(&self) -> usize {
        let per_line = RUN_LINE_WORDS_PER_LINE * self.shorter_lines;
        RUN_MIN_LINE_WORDS.min(per_line.div_ceil(10).max(RUN_MIN_SHORT_LINE_WORDS))
    }

    /// Whether the overlap identifies the page: a passage of at least
    /// [`RUN_MIN_WORDS`] words, an edge-to-edge passage of at least
    /// [`RUN_MIN_EDGE_WORDS`] words, or at least [`RUN_MIN_LINES`] chained same
    /// lines with [`Overlap::line_words_needed`] matching words.
    #[must_use]
    pub fn is_strong(&self) -> bool {
        self.words >= RUN_MIN_WORDS
            || self.edge_words >= RUN_MIN_EDGE_WORDS
            || (self.lines >= RUN_MIN_LINES && self.line_words >= self.line_words_needed())
    }

    /// Whether the shared lines (in order) cover less than half of the
    /// smaller observation's lines: one passage rather than a shot inside
    /// another.
    #[must_use]
    pub const fn is_passage(&self) -> bool {
        self.lines * 2 < self.shorter_lines
    }

    /// Whether there is some ordered overlap (a third of the identifying
    /// thresholds): enough together with the same printed page number.
    #[must_use]
    pub const fn is_some(&self) -> bool {
        self.words * 3 >= RUN_MIN_WORDS
            || self.edge_words * 3 >= RUN_MIN_WORDS
            || self.line_words * 3 >= RUN_MIN_LINE_WORDS
    }

    /// How far past the thresholds the overlap is, 0-1 (1 at twice a
    /// threshold).
    #[must_use]
    pub fn excess(&self) -> f32 {
        let words =
            ratio(self.words, RUN_MIN_WORDS).max(ratio(self.edge_words, RUN_MIN_EDGE_WORDS));
        let lines = ratio(self.line_words, self.line_words_needed());
        (words.max(lines) - 1.0).clamp(0.0, 1.0)
    }
}

fn ordered_overlap(a: &Fingerprint, b: &Fingerprint) -> Overlap {
    let pairs = same_lines(a, b);
    let chain = line_chain(&pairs, (&line_ranks(a), &line_ranks(b)));
    // Both go on with other lines before or after the shared ones: a passage
    // two pages share (a repeated epigraph or boilerplate), not two shots of
    // one page, whose text would go on alike unless a shot ends there. Lines
    // go on alike when they read alike, or, when either shot has lines cut
    // by a hand or the frame, (within a line) are a same-line
    // pair of at least [`RUN_PAIRED_WORDS`] words where one line starts
    // inside the other (a partial line: a hand moved between shots swaps
    // which shot's lines start inside the other's, and the chain's
    // orientation with it). Identical lines (both orientations) do not
    // count: two pages share those (dialogue tags).
    let partial: Vec<(usize, usize)> = pairs
        .iter()
        .filter(|&&(i, j, words, orientation)| {
            words >= RUN_PAIRED_WORDS
                && !pairs
                    .iter()
                    .any(|&(oi, oj, _, other)| oi == i && oj == j && other != orientation)
        })
        .map(|&(i, j, _, _)| {
            (
                usize::try_from(i).unwrap_or(usize::MAX),
                usize::try_from(j).unwrap_or(usize::MAX),
            )
        })
        .collect();
    let hands = a.cut.iter().any(|cut| *cut) || b.cut.iter().any(|cut| *cut);
    let paired = |i: usize, j: usize| {
        hands
            && partial
                .iter()
                .any(|&(pi, pj)| pi.abs_diff(i) <= 1 && pj.abs_diff(j) <= 1)
    };
    let alike = |i: usize, j: usize| lines_alike(a, i, b, j) || paired(i, j);
    let d = RUN_DIVERGE_LINES;
    let (lines_a, lines_b) = (line_count(a), line_count(b));
    let before = chain.first.0 >= d
        && chain.first.1 >= d
        && (1..=d)
            .filter(|t| alike(chain.first.0 - t, chain.first.1 - t))
            .count()
            * 2
            < d;
    let after = lines_a >= chain.last.0 + 1 + d
        && lines_b >= chain.last.1 + 1 + d
        && (1..=d)
            .filter(|t| alike(chain.last.0 + t, chain.last.1 + t))
            .count()
            * 2
            < d;
    let diverging = chain.lines > 0 && (before || after);
    if diverging {
        return Overlap {
            shorter_lines: line_count(a).min(line_count(b)),
            ..Overlap::default()
        };
    }
    let (words, edge_words) = passage_words(a, b);
    Overlap {
        words,
        edge_words,
        lines: chain.lines,
        line_words: chain.words,
        shorter_lines: line_count(a).min(line_count(b)),
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Clamped to 0..=1000.
fn confidence_milli(confidence: f32) -> u16 {
    (confidence.clamp(0.0, 1.0) * 1000.0).round() as u16
}

fn headers_compatible(a: &Fingerprint, b: &Fingerprint) -> bool {
    match (&a.header, &b.header) {
        (Some(x), Some(y)) => edit_similarity(x, y) >= HEADER_COMPATIBLE,
        _ => true,
    }
}

fn same_label(a: &Fingerprint, b: &Fingerprint) -> bool {
    match (a.label_value(), b.label_value()) {
        (Some((x, cx)), Some((y, cy))) => {
            x == y && cx >= LABEL_RULE_MIN_CONFIDENCE && cy >= LABEL_RULE_MIN_CONFIDENCE
        }
        _ => false,
    }
}

/// Which rule says two observations show the same page.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Evidence {
    /// Text similarity ≥ [`SAME_PAGE_SIMILARITY`].
    Text(f32),
    /// A partial shot contained in a fuller one.
    Containment(f32),
    /// Same printed label, compatible header, similarity ≥
    /// [`SAME_LABEL_SIMILARITY`].
    Label(f32),
    /// Two short pages with the same printed label and compatible header.
    ShortLabel,
    /// Partial shots sharing a passage in order: a shared passage of at
    /// least [`RUN_MIN_WORDS`] words or a chain of same lines with at least
    /// [`RUN_MIN_LINE_WORDS`] matching words (see [`Overlap`]).
    Overlap(Overlap),
}

impl Evidence {
    /// Merge priority (higher merges first).
    #[must_use]
    pub fn strength(self) -> f32 {
        match self {
            Self::Text(similarity) => 2.0 + similarity,
            Self::Containment(value) => value.mul_add(0.4, 1.5),
            Self::Label(similarity) => 1.0 + similarity,
            Self::ShortLabel => 0.5,
            Self::Overlap(overlap) => 0.2f32.mul_add(overlap.excess(), 1.3),
        }
    }

    /// Probability-like score 0-1 for the evidence.
    #[must_use]
    pub fn probability(self) -> f32 {
        match self {
            Self::Text(similarity) => 0.15f32.mul_add(
                ((similarity - SAME_PAGE_SIMILARITY) / 0.3).clamp(0.0, 1.0),
                0.85,
            ),
            Self::Containment(value) => 0.2f32.mul_add(
                ((value - SAME_PAGE_CONTAINMENT) / 0.5).clamp(0.0, 1.0),
                0.75,
            ),
            Self::Label(similarity) => 0.25f32.mul_add(
                ((similarity - SAME_LABEL_SIMILARITY) / 0.3).clamp(0.0, 1.0),
                0.6,
            ),
            Self::ShortLabel => 0.6,
            Self::Overlap(overlap) => 0.15f32.mul_add(overlap.excess(), 0.75),
        }
    }
}

/// Text similarity ([`Fingerprint::similarity`]) at which two observations
/// of about the same size are the same page whatever labels they read (see
/// [`text_overwhelms`]).
pub const MISREAD_LABEL_SIMILARITY: f32 = 0.7;

/// How many times one set's summed label confidence must outweigh the
/// other's for a [`text_overwhelms`] pair to join sets whose labels differ.
///
/// Two shots alone, equally sure of different numbers, stay apart.
pub const MISREAD_MAJORITY: f32 = 1.5;

/// Smallest ratio of the two observations' 5-shingle counts for
/// [`text_overwhelms`]: a shot holding much more text (a spread detected as
/// one page) must not vouch for either page.
pub const MISREAD_LABEL_SIZE_RATIO: f32 = 0.6;

/// Whether two observations' text is so much the same page that a label
/// either read is a misread, whatever the digits.
///
/// Both are long, about the same size ([`MISREAD_LABEL_SIZE_RATIO`]), with
/// 5-shingle Jaccard at least [`LABEL_VETO_OVERRIDE_J5`] and similarity at
/// least [`MISREAD_LABEL_SIMILARITY`].
///
/// Real shots misread page numbers in ways no digit confusion covers (a
/// footnote digit or the fast margin pass taken for the number: "1" or "4"
/// on page 6); distinct pages, even of very repetitive prose, stay far below
/// these thresholds.
#[must_use]
pub fn text_overwhelms(a: &Fingerprint, b: &Fingerprint) -> bool {
    text_alike(a, b) || lines_overwhelm(a, b)
}

/// Fewest lines of a same-line chain (see [`Overlap`]) that makes two shots
/// the same page whatever labels they read (see [`lines_overwhelm`]).
pub const MISREAD_CHAIN_LINES: usize = 10;

/// Fewest matching words of such a chain (distinct pages of very repetitive
/// prose reach 26).
pub const MISREAD_CHAIN_WORDS: usize = 72;

/// Whether two shots share a long chain of lines, whatever numbers they read.
///
/// At least [`MISREAD_CHAIN_LINES`] lines in order with
/// [`MISREAD_CHAIN_WORDS`] matching words, more than half the lines of
/// either shot: hand shots of one page (whose 5-shingle Jaccard stays low:
/// each misses different words) are the same page even when one of them
/// misread its number.
#[must_use]
pub fn lines_overwhelm(a: &Fingerprint, b: &Fingerprint) -> bool {
    if a.is_short() || b.is_short() || intersection(&a.sample3, &b.sample3) == 0 {
        return false;
    }
    let overlap = a.ordered_overlap(b);
    // The chain must cover most of both shots: a shot holding two pages'
    // text (a misdetected spread) shares all of each page's lines, but they
    // are only half of its own.
    let longer = line_count(a).max(line_count(b));
    overlap.lines >= MISREAD_CHAIN_LINES
        && overlap.line_words >= MISREAD_CHAIN_WORDS
        && overlap.lines * 2 > longer
}

/// The J5 / similarity part of [`text_overwhelms`].
fn text_alike(a: &Fingerprint, b: &Fingerprint) -> bool {
    let (small, large) = (
        a.shingles5.len().min(b.shingles5.len()),
        a.shingles5.len().max(b.shingles5.len()),
    );
    !a.is_short()
        && !b.is_short()
        && ratio(small, large) >= MISREAD_LABEL_SIZE_RATIO
        && a.jaccard5(b) >= LABEL_VETO_OVERRIDE_J5
        && a.similarity(b) >= MISREAD_LABEL_SIMILARITY
}

/// Whether two observations carry different, confidently read labels.
///
/// Such observations are different pages unless the text overlap reaches
/// [`LABEL_VETO_OVERRIDE_J5`] and one label is a single-digit OCR confusion
/// of the other (a misread of the same page), or their text
/// [overwhelms](text_overwhelms) the labels.
#[must_use]
pub fn labels_conflict(a: &Fingerprint, b: &Fingerprint) -> bool {
    match (a.confident_label(), b.confident_label()) {
        (Some(x), Some(y)) if x != y => {
            !((is_confusion(x, y)
                && (a.jaccard5(b) >= LABEL_VETO_OVERRIDE_J5
                    || containment(&a.shingles5, &b.shingles5) >= 2.0 * LABEL_VETO_OVERRIDE_J5))
                || text_overwhelms(a, b))
        }
        _ => false,
    }
}

/// Which differing dominant labels a merge may join (see `UnionFind::union`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Waiver {
    /// None.
    None,
    /// OCR digit confusions, for a pair of confidently labeled shots with
    /// whole-page text overlap.
    Confusion,
    /// Any, when one set's labels outvote the other's: the pair's text is
    /// alike enough ([`text_overwhelms`]).
    Any,
    /// Any: the pair shares a long chain of lines ([`lines_overwhelm`]).
    Chain,
}

fn is_confusion(x: PageLabel, y: PageLabel) -> bool {
    x.style == NumeralStyle::Arabic
        && y.style == NumeralStyle::Arabic
        && crate::labels::confusions(x.value).contains(&y.value)
}

/// Same-page evidence for two observations, if any rule fires. Observations
/// from the same still are never the same page (spread partners).
#[must_use]
pub fn evidence(a: &Fingerprint, b: &Fingerprint) -> Option<Evidence> {
    if a.still_id == b.still_id {
        return None;
    }
    let labeled = same_label(a, b) && headers_compatible(a, b);
    match (a.is_short(), b.is_short()) {
        (false, false) => {
            if labels_conflict(a, b) {
                return None;
            }
            let j5 = a.jaccard5(b);
            // The 3-shingle route only counts with real 5-shingle overlap.
            let similarity = if j5 >= J3_ROUTE_MIN_J5 {
                a.similarity(b)
            } else {
                j5
            };
            if similarity >= SAME_PAGE_SIMILARITY {
                return Some(Evidence::Text(similarity));
            }
            if a.shingles5.len().min(b.shingles5.len()) >= CONTAINMENT_MIN_SHINGLES {
                let c5 = containment(&a.shingles5, &b.shingles5);
                let contained = c5.max(containment(&a.shingles3, &b.shingles3) * 0.95);
                let corroborated =
                    labeled || j5 >= CONTAINMENT_MIN_J5 || c5 >= CONTAINMENT_STRONG_C5;
                // Weak containment must not be one passage both pages share
                // (a repeated epigraph or boilerplate): the shared text must
                // cover the smaller shot's lines, in order.
                if contained >= SAME_PAGE_CONTAINMENT
                    && corroborated
                    && (labeled
                        || c5 >= CONTAINMENT_STRONG_C5
                        || !a.ordered_overlap(b).is_passage())
                {
                    return Some(Evidence::Containment(contained));
                }
            }
            if intersection(&a.shingles3, &b.shingles3) >= RUN_MIN_SHARED_SHINGLES {
                let overlap = a.ordered_overlap(b);
                if overlap.is_strong() {
                    return Some(Evidence::Overlap(overlap));
                }
                // The same printed number plus some text in order: partial
                // shots of one page that overlap little.
                if labeled && overlap.is_some() {
                    return Some(Evidence::Label(similarity));
                }
            }
            (labeled && similarity.max(j5) >= SAME_LABEL_SIMILARITY)
                .then_some(Evidence::Label(similarity))
        }
        (true, true) => {
            if !labeled {
                return None;
            }
            // Both have some text but it shares nothing: different pages.
            let disjoint = a.shingles3.len() >= 3
                && b.shingles3.len() >= 3
                && jaccard(&a.shingles3, &b.shingles3) == 0.0;
            (!disjoint).then_some(Evidence::ShortLabel)
        }
        _ => {
            let (short, long) = if a.is_short() { (a, b) } else { (b, a) };
            (labeled
                && !short.shingles3.is_empty()
                && containment(&short.shingles3, &long.shingles3) >= 0.5)
                .then_some(Evidence::ShortLabel)
        }
    }
}

/// Probability that two fingerprints show the same physical page.
#[must_use]
pub fn fingerprint_score(a: &Fingerprint, b: &Fingerprint) -> f32 {
    if a.id == b.id {
        return 1.0;
    }
    if a.still_id == b.still_id {
        return 0.0;
    }
    if let Some(evidence) = evidence(a, b) {
        return evidence.probability();
    }
    if labels_conflict(a, b) {
        return 0.05;
    }
    let similarity = if a.is_short() || b.is_short() {
        0.0
    } else {
        a.similarity(b)
    };
    let mut score = 0.45 * (similarity / SAME_PAGE_SIMILARITY).clamp(0.0, 1.0);
    if let (Some((x, cx)), Some((y, cy))) = (a.label_value(), b.label_value())
        && x != y
        && cx >= 0.7
        && cy >= 0.7
    {
        score *= 0.5;
    }
    score
}

struct UnionFind {
    parent: Vec<usize>,
    stills: Vec<BTreeSet<i64>>,
    /// Summed confidence of confidently read labels, per root.
    labels: Vec<BTreeMap<PageLabel, f32>>,
}

impl UnionFind {
    fn new(fingerprints: &[Fingerprint]) -> Self {
        Self {
            parent: (0..fingerprints.len()).collect(),
            stills: fingerprints
                .iter()
                .map(|fp| BTreeSet::from([fp.still_id]))
                .collect(),
            labels: fingerprints
                .iter()
                .map(|fp| {
                    fp.label_value()
                        .filter(|(_, confidence)| *confidence >= LABEL_VETO_CONFIDENCE)
                        .into_iter()
                        .collect()
                })
                .collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    /// Whether one set's dominant label outweighs the other's by
    /// [`MISREAD_MAJORITY`] (summed read confidence): the other is then the
    /// misread.
    fn outvoted(&self, a: usize, b: usize) -> bool {
        let weight = |root: usize| self.labels[root].values().copied().fold(0.0_f32, f32::max);
        let (wa, wb) = (weight(a), weight(b));
        wa.max(wb) >= MISREAD_MAJORITY * wa.min(wb)
    }

    /// The label with the most summed confidence in the set rooted at `root`.
    fn dominant(&self, root: usize) -> Option<PageLabel> {
        self.labels[root]
            .iter()
            .max_by(|x, y| x.1.total_cmp(y.1).then(y.0.cmp(x.0)))
            .map(|(label, _)| *label)
    }

    /// Unions the sets of `a` and `b`; unless `force`, refuses when they
    /// share a still or when their dominant confident labels differ, unless
    /// the pair's `waiver` allows it: they are an OCR digit confusion of
    /// each other and the pair is vetted (both confidently labeled,
    /// whole-page text overlap: checked by [`labels_conflict`]), or the
    /// pair's own text [overwhelms](text_overwhelms) any label. So an
    /// unlabeled bridging observation (e.g. a misdetected spread holding two
    /// pages' text) never chains two differently numbered pages. Returns
    /// whether they are now one set.
    fn union(&mut self, a: usize, b: usize, force: bool, waiver: Waiver) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return true;
        }
        if !force {
            if !self.stills[ra].is_disjoint(&self.stills[rb]) {
                return false;
            }
            if let (Some(x), Some(y)) = (self.dominant(ra), self.dominant(rb))
                && x != y
                && !(waiver == Waiver::Chain
                    || (waiver == Waiver::Any && self.outvoted(ra, rb))
                    || (waiver != Waiver::None && is_confusion(x, y)))
            {
                return false;
            }
        }
        // Deterministic: the smaller index becomes the root.
        let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
        let moved = std::mem::take(&mut self.stills[child]);
        self.stills[root].extend(moved);
        let moved = std::mem::take(&mut self.labels[child]);
        for (label, weight) in moved {
            *self.labels[root].entry(label).or_insert(0.0) += weight;
        }
        self.parent[child] = root;
        true
    }
}

/// Candidate pairs from MinHash LSH buckets, printed-label groups and sampled
/// 5-shingle postings.
fn candidate_pairs(fingerprints: &[Fingerprint]) -> Vec<(usize, usize)> {
    let mut entries: Vec<(u64, usize)> = Vec::new();
    for (index, fp) in fingerprints.iter().enumerate() {
        if fp.is_short() {
            continue;
        }
        for (band, rows) in fp.minhash.chunks(LSH_ROWS).enumerate() {
            let key = rows
                .iter()
                .fold(band as u64, |acc, row| mix64(acc.rotate_left(29) ^ row));
            entries.push((key, index));
        }
    }
    let mut label_entries: Vec<(PageLabel, usize)> = fingerprints
        .iter()
        .enumerate()
        .filter_map(|(index, fp)| {
            fp.label_value()
                .filter(|(_, confidence)| *confidence >= LABEL_RULE_MIN_CONFIDENCE)
                .map(|(label, _)| (label, index))
        })
        .collect();
    // Sampled 5-shingle postings: pairs sharing any sampled shingle. Finds
    // partial shots (occluded, clipped) whose Jaccard is too low for LSH.
    let mut postings: Vec<(u64, usize)> = fingerprints
        .iter()
        .enumerate()
        .flat_map(|(index, fp)| {
            fp.shingles5
                .iter()
                .filter(|shingle| *shingle % SHINGLE_SAMPLE == 0)
                .map(move |shingle| (*shingle, index))
        })
        .collect();
    entries.sort_unstable();
    label_entries.sort_unstable();
    postings.sort_unstable();

    let mut pairs = Vec::new();
    push_group_pairs(&entries, &mut pairs);
    push_group_pairs(&label_entries, &mut pairs);
    push_group_pairs(&postings, &mut pairs);
    // Captures close in time that share some 3-shingles: partial shots of
    // one page overlapping by a few lines, left and right crops (their lines
    // share only a few words in the middle), usually taken one after another.
    let mut by_time: Vec<usize> = (0..fingerprints.len()).collect();
    by_time.sort_by_key(|&index| (fingerprints[index].seq, fingerprints[index].id));
    for (k, &a) in by_time.iter().enumerate() {
        for &b in by_time.iter().skip(k + 1).take(CAPTURE_WINDOW) {
            let (x, y) = (&fingerprints[a], &fingerprints[b]);
            if !x.is_short()
                && !y.is_short()
                && intersection(&x.sample3, &y.sample3) > 0
                && intersection(&x.shingles3, &y.shingles3) >= RUN_MIN_SHARED_SHINGLES
            {
                pairs.push(pair_key(a, b));
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs.into_iter().map(pair_of).collect()
}

/// A candidate pair `(min, max)` packed into one integer (cheap to sort and
/// deduplicate: tens of thousands of duplicates per solve).
fn pair_key(a: usize, b: usize) -> u64 {
    let (low, high) = (a.min(b), a.max(b));
    (u64::try_from(low).unwrap_or(u64::MAX) << 32) | u64::try_from(high).unwrap_or(u64::MAX)
}

/// The pair packed by [`pair_key`].
fn pair_of(key: u64) -> (usize, usize) {
    (
        usize::try_from(key >> 32).unwrap_or(usize::MAX),
        usize::try_from(key & u64::from(u32::MAX)).unwrap_or(usize::MAX),
    )
}

fn push_group_pairs<K: PartialEq>(entries: &[(K, usize)], pairs: &mut Vec<u64>) {
    let mut start = 0;
    while start < entries.len() {
        let mut end = start + 1;
        while end < entries.len() && entries[end].0 == entries[start].0 {
            end += 1;
        }
        let group = &entries[start..end];
        if group.len() <= MAX_BUCKET {
            for (i, (_, a)) in group.iter().enumerate() {
                for (_, b) in &group[i + 1..] {
                    if a != b {
                        pairs.push(pair_key(*a, *b));
                    }
                }
            }
        }
        start = end;
    }
}

/// Observations with more than this times the book's typical (90th
/// percentile) text are oversized: probably a two-page spread detected as
/// one page. They take part only in [`OVERSIZED_SAME_TEXT`] merges.
pub const OVERSIZED_FACTOR: f32 = 1.6;

/// Text similarity at which an oversized observation still merges (another
/// shot of the same spread).
pub const OVERSIZED_SAME_TEXT: f32 = 0.75;

/// Minimum non-short observations to estimate the typical text size.
const OVERSIZED_MIN_SAMPLE: usize = 10;

/// Indices of oversized observations (see [`OVERSIZED_FACTOR`]).
fn oversized(fingerprints: &[Fingerprint]) -> BTreeSet<usize> {
    let mut sizes: Vec<usize> = fingerprints
        .iter()
        .filter(|fp| !fp.is_short())
        .map(|fp| fp.shingles5.len())
        .collect();
    if sizes.len() < OVERSIZED_MIN_SAMPLE {
        return BTreeSet::new();
    }
    sizes.sort_unstable();
    let typical = sizes[sizes.len() * 9 / 10];
    fingerprints
        .iter()
        .enumerate()
        .filter(|(_, fp)| ratio(fp.shingles5.len(), typical) > OVERSIZED_FACTOR)
        .map(|(index, _)| index)
        .collect()
}

/// Clusters fingerprints (sorted by id) into physical pages.
///
/// * `forced` pairs are merged unconditionally first (Merge overrides).
/// * `detached` indices take part in no automatic merge (Detach overrides).
/// * Automatic merges are applied strongest evidence first and never join
///   two sets containing observations of the same still, nor sets whose
///   dominant confident labels differ (unless an OCR confusion joined by
///   whole-page text overlap).
/// * Oversized observations (see [`OVERSIZED_FACTOR`]) only join near
///   identical text.
///
/// Returns clusters as ascending index lists, ordered by smallest index.
#[must_use]
pub fn cluster(
    fingerprints: &[Fingerprint],
    forced: &[(usize, usize)],
    detached: &BTreeSet<usize>,
) -> Vec<Vec<usize>> {
    let mut sets = UnionFind::new(fingerprints);
    for (a, b) in forced {
        sets.union(*a, *b, true, Waiver::Any);
    }
    let oversized = oversized(fingerprints);
    let mut merges: Vec<(f32, usize, usize, Waiver)> = candidate_pairs(fingerprints)
        .into_iter()
        .filter(|(a, b)| !detached.contains(a) && !detached.contains(b))
        .filter_map(|(a, b)| {
            let ev = evidence(&fingerprints[a], &fingerprints[b])?;
            // An oversized observation (two pages' text) only joins another
            // shot of the same oversized text.
            if (oversized.contains(&a) || oversized.contains(&b))
                && !matches!(ev, Evidence::Text(similarity) if similarity >= OVERSIZED_SAME_TEXT)
            {
                log::debug!(
                    "ordering.oversized_merge_refused a={} b={}",
                    fingerprints[a].id,
                    fingerprints[b].id
                );
                return None;
            }
            // Only a pair whose own labels were vetted by `labels_conflict`
            // may join confusable labels; only one whose text overwhelms
            // labels may join any.
            let (fa, fb) = (&fingerprints[a], &fingerprints[b]);
            let waiver = if text_alike(fa, fb) {
                Waiver::Any
            } else if matches!(ev, Evidence::Text(_) | Evidence::Containment(_))
                && fingerprints[a].confident_label().is_some()
                && fingerprints[b].confident_label().is_some()
            {
                Waiver::Confusion
            } else {
                Waiver::None
            };
            Some((ev.strength(), a, b, waiver))
        })
        .collect();
    merges.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    // Pairs whose text overwhelms their labels but whose sets' labels did
    // not (yet) outvote each other are retried once all other merges are
    // done (more shots of the page may have joined by then).
    let mut refused = Vec::new();
    for (_, a, b, waiver) in merges {
        if sets.union(a, b, false, waiver) {
            continue;
        }
        // Refused (labels, mostly): a long chain of shared lines waives
        // any labels (computed only now: refusals are rare).
        if lines_overwhelm(&fingerprints[a], &fingerprints[b])
            && sets.union(a, b, false, Waiver::Chain)
        {
            continue;
        }
        if waiver != Waiver::None {
            refused.push((a, b));
        }
    }
    for (a, b) in refused {
        sets.union(a, b, false, Waiver::Any);
    }
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let mut slot_of_root = vec![usize::MAX; fingerprints.len()];
    for index in 0..fingerprints.len() {
        let root = sets.find(index);
        if slot_of_root[root] == usize::MAX {
            slot_of_root[root] = clusters.len();
            clusters.push(Vec::new());
        }
        clusters[slot_of_root[root]].push(index);
    }
    clusters
}
