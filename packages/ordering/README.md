# bocr_ordering

Page identity clustering, multi-shot fusion and page order solving for bocr.

```rust
pub fn solve(observations: &[Observation], overrides: &[OrderOverride]) -> OrderedBook;
pub fn same_page_score(a: &Observation, b: &Observation) -> f32; // live "already captured"
pub fn continuity(prev: &str, next: &str) -> f32;                 // text flow across a page break
```

Also public: `cluster` (identity step only), `fuse` (line fusion), `completeness` (per-page
"how much of this page was captured" estimate), `page_coverage` (what of a page is still
unread, in the live camera's frame), `page_text_clean`, `Fingerprint` + `fingerprint_score` /
`evidence` / `Fingerprint::ordered_overlap` (cache a fingerprint per observation for repeated
live checks), `confusions` (OCR digit confusions), `Boundary`, and the thresholds.

`solve` is pure and deterministic (`BTreeMap`s, stable sorts, seeded hashing); input order
does not matter. 800 observations solve in a few milliseconds in release builds.

## Algorithm

1. **Identity.** Body text is normalized (lowercase, alphanumeric words) into word 5- and
   3-shingle sets. Candidate pairs come from MinHash LSH (64-bin one-permutation MinHash over
   3-shingles, seeded and densified, 32 bands × 2 rows), printed-label groups and a 1-in-4
   sample of 5-shingle postings (finds partial shots). 3-shingles survive OCR noise better:
   one bad word destroys five 5-shingles. A pair is the same page when (exact sets):
   * `J5` ≥ 0.5, or `J5` ≥ 0.25 and `J3 / 0.6` ≥ 0.5 (3-shingles alone are not identity
     evidence: books repeat phrases), or
   * containment `|A∩B| / min(|A|,|B|)` ≥ 0.3 (both ≥ 20 5-shingles; occluded shots) when
     corroborated by the same label, `J5` ≥ 0.15 or 5-shingle containment ≥ 0.6, or
   * same printed label (confidence ≥ 0.3) + compatible header (edit similarity ≥ 0.6) +
     similarity ≥ 0.2, or, for two short pages (< 8 5-shingles: blank, illustration), same
     label + compatible header.

   **Label veto:** labels read with confidence ≥ 0.5 that differ block a pair unless one is
   a single-digit OCR confusion of the other and `J5` ≥ 0.3 (or 5-shingle containment ≥ 0.6);
   clusters whose dominant confident labels differ (and are not confusions) never merge.

   * **ordered overlap** (partial shots: top + bottom crop, left + right crop, thumb over a
     corner). Candidates also include each capture's next 4 captures when they share a
     3-shingle. Measured from shared word 3-grams in order (`Overlap`): a passage of ≥ 24 words
     in step on both sides (≤ 2 OCR-damaged words between anchors) whose line breaks fall on
     the same words; or a passage of ≥ 10 words (extended by typo-tolerant word matches) made of
     whole lines running from the start of one shot to the end of the other (within one line:
     the line at a crop edge is often unreadable); or a chain of ≥ 4 "same lines" (one line
     starts, at its first or second word, inside the other and they agree to the end: identical
     lines, a cropped line in the full one, the left and right parts of one line; one
     orientation per chain, ≤ 3 skipped lines) with ≥ 36 matching words (2 per line of the
     shorter shot for short pages, at least 16). The same printed label plus a third of these
     thresholds also suffices. **Divergence veto:** when both shots go on with ≥ 4 lines of
     other text (not noisy readings of the same lines) before or after their shared lines, the
     shared text is a passage two pages share (repeated epigraph, boilerplate): no overlap
     evidence, and weak containment (< 0.6 5-shingle containment, unlabeled) is vetoed too.
     Distinct pages of a ten-phrase-vocabulary text (60 pages) reach at most 17 passage words,
     0 edge words and 26 line-chain words.

   **Misread numbers:** two shots of about the same size (5-shingle counts within 0.6×) with
   `J5` ≥ 0.3 and similarity ≥ 0.7 are the same page whatever numbers they read (a footnote
   digit or the margin pass read as the number), and may join sets with different dominant
   labels when one set's label outweighs the other's 1.5× (summed confidence; such pairs
   are retried after all other merges). Two lone shots equally sure of different numbers
   stay apart. Hand shots: lines cut by a hand count as alike in the divergence veto; in
   same-line chains a cut line may have a third of its words misread (from 4 matches), and
   fragment lines of ≤ 2 words do not count when spacing the chain.

   Union-find merges strongest evidence first and never joins sets containing the same still
   (spread partners). Sets whose dominant confident labels differ only join through a pair of
   two confidently labeled shots with whole-page text overlap (Text/Containment) whose labels
   are a digit confusion, so an unlabeled bridging shot never chains two numbered pages.
   Oversized observations (> 1.6 × the 90th-percentile text size, ≥ 10 observations: a spread
   detected as one page) only join near-identical text (similarity ≥ 0.75). `Merge` overrides
   are forced first; `Detach`ed observations take part in no automatic merge (the later of
   conflicting Detach/Merge wins, conflict reported).
2. **Fusion.** Base = `PreferShot` or highest `quality_score` (tie: lowest id). Other shots,
   best first, are aligned line-by-line by a maximum-weight common subsequence with free gaps
   (overlap-aware: any vertical offset), anchored on lines identical and unique on both sides,
   the stretches between them banded ±4 around the offsets of identical lines and the
   diagonal, full matrix when no line is identical (line similarity = exact match, else
   word-multiset Dice when clearly high/low, else character-trigram Dice; ≥ 0.5 to align).
   Cut lines (`OcrLine::cut_start`/`cut_end`: hand or frame edge) also align with a line
   containing their words, and a left part with a right part sharing a word.
   Aligned lines merge word by word (fuzzy word LCS preferring contiguous matches, ≥ 2 matches
   forming a dense block): matched words are voted on (clearly more plausible, then more
   votes, then more confident). Of the unmatched starts/ends, a reading not cut there beats a
   cut one, then a confident one beats an unconfident one, then one clearly longer *in
   letters* (≥ 1.5 × + 3) wins (the other was cut); similar spans are rival readings of the
   same words and are voted on as runs. (Counting tokens let "fhe J nities" beat
   "opportunities".) The left and right parts of a line cut by hands on opposite sides join
   at the words both read, or end to end. Lines that do not share enough words keep the
   better reading (full over shorter cut, non-suspect, more plausible). Other-shot lines
   before the first / after the last aligned pair extend the page; inside, they are inserted
   where the base has nothing. Inserted lines need confidence ≥ 60, or ≥ 25 with ≥ 70%
   dictionary words. Unaligned runs on both sides pair positionally (fully if equal length,
   else from the side next to the aligned lines at the page's ends); runs holding a cut line
   pair in order by a looser similarity instead (lines hidden whole in one shot get
   inserted). A shot sharing no line yet is retried after the others. Finally a top/bottom
   line read by one shot only is dropped when ≥ 2 other shots showed that place (page image,
   not occluded, past their own lines) and read nothing: a running footer or header one shot
   took for body text. Every fused line lists the shot lines it was read from (`readings`)
   and whether it is still cut. Before aligning, a shot's line cut at its end and a line cut at
   its start to its right whose first word lies where the left part's text line arrives past
   the hand (continued with the parts' own word slope, else the shot's typical slope, within
   0.6 word heights; closest fits first: tilted and curled pages) are joined into one line
   with a hole; a reading that saw the middle fills it, and a
   hole no shot filled leaves the line cut at the end. A word one shot read between two
   matched words that ≥ 2 more shots read nothing for (a stray mark) is dropped. Inside the
   page, a suspect or cut line read by one shot is dropped when ≥ 2 other shots read their
   nearest lines above and below it less than 1.5 pitches apart (no room for it), the place not
   occluded. A cut line whose words read in order inside an uncut line ≤ 3 lines away is that
   line's part and is folded into it; a line's tail that only cut readings have, past where
   ≥ 2 more uncut readings end, is dropped (neighbour-page text past the crop edge). A line the lexicon flags (rare names, a footnote digit) is
   not suspect when 2 shots read the same normalized words (one word may be ≤ 2 characters
   off) confidently (line confidence ≥ 70), not layout-suspect and not cut, and the line is
   fairly plausible (badness ≤ 0.35), or when 3 such shots do.
3. **Labels.** Per page, printed numbers are combined by noisy-OR confidence. Candidates: read
   labels, single-digit OCR confusions (`1↔7`, `3↔8`, `5↔6`, `5↔8`, `6↔8`, ...) and partner-derived
   labels. Scores: read confidence (unread candidates −0.35), spread parity (left even, right
   odd: +0.3/−0.6), capture neighbors 1/2/3 pages behind/ahead (+0.2/+0.1/+0.05, +0.35 when
   sandwiched exactly), no supporting neighbor (−0.15, −0.4 for an outlier), another page
   confidently claiming the label (−0.5). Spread pairs are resolved jointly (`L`, `L+1`, +0.8).
   Four synchronous rounds. `SetLabel` overrides are final. Labels that differ from the read are
   `label_inferred` / `Placement::CorrectedNumber`.
4. **Order.** Pages with label confidence ≥ 0.3 are anchors, sorted by label. Other pages
   (partner-linked ones move together) go into gaps between anchors, greedily by best score:
   capture adjacency (nearest captures, chained through unlabeled pages, revisits
   down-weighted, partner of an anchor = strong), continuity gain, remaining free numbers in the
   gap, and their own low-confidence reading. Inside a gap, ≤ 6 units are ordered by exhaustive
   permutation (continuity + capture order). Free numbers are assigned to gap pages by a small DP
   (parity, continuity, read hints); pages before the first anchor (or a roman → arabic boundary)
   take the numbers just below it. Junk-like text (< 50% dictionary words) gets no inferred
   number. No anchors at all: greedy chain from the first capture, preferring the next capture
   unless continuity clearly prefers another page. `PlaceAfter` pins are applied last in id
   order (`Placement::Pinned`); unsatisfied pins are `OverrideConflict`s with the later pins
   that broke them. `Exclude` drops the page before labeling.
5. **Gaps and issues.** Numbers between a page's label and the next present label of the same
   style become `Slot::Missing` right after it: `LikelyText` if the run is ≥ 3 or
   `continuity(prev, next)` ≤ 0.35, `LikelyBlank` for a single page with continuity ≥ 0.9,
   else `Unknown`. `AcknowledgeMissing` marks them and suppresses the issue. Issues are sorted:
   Missing(LikelyText) > LowQuality(Poor) > DuplicateLabel > UncertainOrder (< 0.5) >
   Missing(other) > LowQuality(Acceptable) > OverrideConflict, ties by page order.

**Completeness** (`completeness(&book)`, per page key): `vertical` = fused lines / the
book's typical full page (75th percentile of line counts; a chapter opener, starting with a
short heading line, counts against half a page; a chapter's or the book's last page ending a
sentence before a heading, a likely-blank gap or the end counts as complete), `horizontal` =
the page's 75th-percentile line length / the book's median, `fraction` = their product
(values ≥ 0.9 reported as 1). No entries with fewer than 5 pages with text; pages without
text have no entry.

**Coverage** (`page_coverage(page, observations, completeness)`, for the live scan view):
`PageCoverage { done, reference, missing, where_missing }` in the frame of the page's most
recent shot (`reference`). Each member shot is placed relative to the fused lines through
`FusedLine::readings` (line centers, piecewise linear; text column from its line edges), so
`missing` (rectangles normalized by the reference shot's `page_size`) means "no shot has seen
this part clearly": the unseen part of every line still cut, the band of every suspect line
fewer than 2 shots saw unobstructed (read uncut, not under a hand), and every place in the text
column no shot saw while at least one shot had a hand (`occluded`) over it (including whole
lines hidden in every shot). Suspect lines that ≥ 2 shots saw unobstructed are "seen but
unreadable" (`unreadable_lines`): not shaded, not blocking. `done` = lines, nothing missing,
and complete (both ends seen, else completeness ≥ 0.9 when known).
`where_missing` sums the areas into Left/Right/Top/Bottom/Middle for guidance text. One page
costs well under a millisecond (a 4-rows-per-line × 16-column grid sampled per shot).

**Continuity** looks at how the previous page ends (sentence end, clause punctuation, bare
word, hyphen) and how the next starts (lowercase/uppercase), checks hyphen joins against
`bocr_lexicon`, a tiny function-word bigram rule and quote balance; ~0.95 for a dictionary
hyphen join, ~0.85-0.93 for a continuing sentence, ~0.6 neutral, ≤ 0.2 for clear breaks.

## Testing

The `testing` feature exposes `bocr_ordering::testing`: a synthetic book generator (roman
front matter, unnumbered chapter openers, sentences and hyphenated words across page breaks,
blank pages, alternating headers), a scan simulator (spreads or single pages, skips,
backtracking, repeats, OCR noise, occlusion, digit-confusion misreads, junk, and with
`ScanSpec::partial` pages captured only as 2-3 partial shots: top/bottom or three-band
vertical crops with garbled cut-edge lines, left/right crops with cut words, a thumb over a
corner plus a crop showing it, page numbers only when in view; with `ScanSpec::hands` pages
shot 2-3 times with a hand moved between shots, see `hand_layouts`: words under the hand
dropped, lines under it absent, cut flags, `occluded`, `page_size` and per-shot framing),
`crop_page` and `hand_shot` for hand-built crops and hand shots, `evaluate` against ground truth and `line_recall` (true lines found in fused text, in
order). Property tests use a fixed seed (`PROPTEST_SEED`, `PROPTEST_CASES`
override).
