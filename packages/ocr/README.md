# bocr_ocr

Tesseract engine pool, page-number parsing and page quality grading for bocr.

## API

* `OcrPool::new(OcrConfig)`: `Send + Sync`; engines are created lazily and reused.
  * `quick_read(&GrayImage, ppi) -> QuickReading`: fast engine only, top/bottom 10% strips.
    Each strip is passed to Tesseract as a sub-slice of the page buffer (no copy) in sparse-text
    mode, with a single-block retry when no number is found. ~40-90 ms per page on a desktop
    host (release).
  * `full_read(&GrayImage, ppi, &FrameMetrics) -> PageReading`: best engine, single
    column segmentation, then `interpret`. ~2-2.5 s for an 1800x2700 page on the host.
  * `full_read_with(.., &ReadOptions)`: text-size normalization, layout, occluder boxes
    (`occluded`), the two-column safety net (`split_columns`, `reread_columns`) and
    Tesseract `variables`. `full_read_timed` also returns `ReadTimings` (prepare, first
    pass, column re-reads, interpretation).

## Slanted and curled pages (`ReadOptions::straighten`, default on)

When perspective or page curl is not fully corrected, rows slope by different amounts down
the page and Tesseract's line finder (one skew per page) reads them in overlapping pieces.
Before the read, rows are traced on the image (`trace_rows`, ~35 ms: vertical strips'
darkness profiles matched by correlation and followed from the middle, no OCR); when they
bend more than 0.8 line pitches away from one common skew, the straightened image is what
is read (one read, no read-detect-reread). A reading still in overlapping pieces
(`is_fragmented`: duplicate words, many lines taller than 2.2 word heights, rows drifting
by more than a word height) gets one more try (a refinement fitted on it, or straightening
when the image was read as is); the reading with fewer duplicate words and suspect lines
wins. Boxes are mapped back to page pixels; layout analysis runs in a levelled frame when
a reading's rows slope.

## Edge cuts

A line is cut at the image's left/right edge only when ink touches the border columns on
at least 15% of its rows while the gaps above and below stay clear there (a shadow, the
page edge or the table along the border is dark in the gaps too). A line that merely
starts near the edge of a tight crop is complete.

## Speed

Nearly all of a full read is LSTM recognition, which scales with the amount of text, not
the image size (rescaling to an x-height of 20/18/16 px saved 5-15% and cost accuracy;
`tessedit_do_invert=0` and single-block segmentation saved nothing). The model is the
lever: `eng_fast` (int8 LSTM) as the full-read language reads a page 2.2x faster than
`eng` (tessdata_best) with the same accuracy on the recorded pages and the synthetic
evaluation (`cargo test -p bocr_ocr --release --test recorded -- --ignored
recorded_timing`, `BOCR_TIMING_VARIANTS=base,fast`; eval `BOCR_EVAL_LANGUAGE=eng_fast`).
The column safety net costs a second pass only when a column gap is found (real
neighbour strips); cutting the first reading at the gap instead (`reread_columns: false`)
is free but leaves woven lines (+2.6 WER points on such pages).
  * `full_ocr` (OCR only), `warm_up` (create engines ahead of time), `workers`.
* `OcrConfig { tessdata_dir, fast_language, best_language, workers }`: `None` tessdata uses
  the embedded `eng` (tessdata_best). On Android use `fast_language = "eng_fast"` with a
  tessdata directory. `workers` defaults to `max(1, cores - 2)`.
* Pure functions: `interpret(PageOcr, &FrameMetrics)`, `interpret_with(.., occluded)`,
  `parse_page_number(&str)`, `grade` / `grade_with(.., occluded)`, `apply_occlusion`,
  `mark_edge_cuts`, `layout_suspects` / `layout_suspects_with`.

## Pool

`workers` full engines are checked out of a `Mutex<Vec<_>> + Condvar` (created on demand,
callers block while all are busy). One separate fast engine serves `quick_read`, so feedback
never waits behind full pages.

`SetRectangle` is not used: with the bundled Tesseract 5.5.2 LSTM engine it found the right
boxes but recognized garbage (confidence 0). Strips are passed as row sub-slices instead.

## Header/footer and page number (`interpret`)

1. Lines are grouped into rows by vertical overlap (a centred title and a corner number in
   separate Tesseract blocks form one row).
2. Noise rows are dropped (neither body nor margin): up to three outermost rows per side in
   the top/bottom 13% with mean confidence < 50 that touch the image edge (page edge, table,
   fingers) or < 35 anywhere (a lone page number excepted), and specks (rows under 0.4 of
   the median row height with at most two words) in those zones.
3. Up to two rows per side are margins when their centre is in the top/bottom 10% of the page
   (13% for a running title: at most 8 words, >= 70% capitals), they have at most 12 words
   (8 for the inner row), and the distance to the nearest body row is at least 1.5 median
   line pitches (1.2 for rows of up to 8 words, 1.0 for a bare page number or a running
   title). A tall (>= 0.85 of the median row) all-capitals top row without a number is a
   chapter heading and stays body ("INTRODUCTION").
4. A page number is a margin token that parses and is alone on its row, at its outer end
   (first word on the left third, last word on the right third), or at either end of a
   running title (`[5] ON MARRIAGE AND FAMILY LIFE`, `ST. JOHN CHRYSOSTOM 6`, centred; OCR
   confidence >= 70), not after `chapter/part/book/section/volume/act`. One-letter marks
   below 60 confidence are ignored when finding the row's ends. Tokens needing confusion
   repairs (`5S`) need confidence >= 80; unbalanced brackets (`2]`) halve the plausibility.
   Confidence = `(0.3 + 0.7 * ocr) * plausibility * position`; position is 1.0 (alone) /
   0.95 (row end) / 0.9 (running title end), times 0.75 when parity disagrees with the side
   (left/verso pages are even). Candidates below 0.2 are dropped; the best across header and
   footer wins and is removed from the header/footer text.
5. Header/footer text of a running title also loses misread numbers, brackets and marks at
   its ends (`[5S] ON MARRIAGE` -> `ON MARRIAGE`).

## Hands and cut lines (`interpret_with`, `ReadOptions::occluded`)

Occluder boxes (page pixels, from vision) are first checked against the text
(`trusted_occluders`): a box through which every crossing text row runs on with sound words
(confidence >= 50, plausible) filling >= 50% of the box's stretch of the text block saw
the text it claims to hide (a shaded page edge or gutter taken for a hand) and is dropped,
as is a box that lies in the side margin. Under a real hand some row is empty. Then words
an occluder covers (>= 30% of their width) are dropped, and so are junk words (confidence
< 30 or implausible) within half a word height of one (finger-edge glyphs); lines an
occluder interrupts are split, and the pieces get `cut_end` / `cut_start` where the text
runs on under the hand (also when the hand sits within 1.2 word heights of a line's
first/last word and that line starts/ends inside its column, not at the column's edge).
Lines whose first word touches the image's left edge (or starts lowercase within a word
height of it) get `cut_start`; last word touching the right edge, `cut_end`. Holes, missing
lines and split rows explained by an occluder are not layout-suspect, nor is a cut line
starting mid-sentence; the cut-end fragment words are left out of the plausibility check.
Grading scales the expected amount of text by the visible fraction of the text area, and a
partial shot (occluder over the text, or >= 3 and >= 20% of the body lines cut by the side
edges) gets `Clipped` (Acceptable at best).

## Two columns in one image (`ReadOptions::split_columns`, default on)

After the first (single-column) pass, word boxes are cut into bands three word heights
high; word-free runs at least 1.2 word heights wide with 2+ words on each side are chained
through the bands (drift <= 1.5 word heights per band, up to 3 bands skipped). A chain over
>= 5 bands and >= 35% of the text bands with 15+ words on each side is a column gap; it
follows the chain (straight-line trend beyond its ends, so it slants with the page). A
column narrower than 35% of the image whose bands mostly reach the outer image edge is a
cut-off strip of the neighbouring page and is dropped; otherwise both columns are read.
Each kept column is re-read with the other side painted in the row's paper colour. Costs
nothing on single-column pages (one extra read per kept column otherwise).

`parse_page_number`: Arabic `1..=2000` without leading zeros, repairing `l I | i -> 1`,
`O o -> 0`, `S s -> 5`, `B -> 8`, `Z z -> 2` only when real digits outnumber or equal the repairs
(-0.15 plausibility each); canonical Roman numerals up to 60 (single letters 0.5, `l` 0.3,
mixed case x0.6).

## Quality (`grade`)

`score = 0.45 * conf + 0.35 * dict + 0.20 * text - penalties`, components ramping mean word
confidence 50 -> 90, dictionary ratio (alphabetic body words of 3+ letters) 0.5 -> 0.92 and body
words 0 -> 150. Penalties: blurry (sharpness > 0 and < 60) 0.10, glare (> 2%) 0.08, clipped 0.10,
no page number 0.05. Good >= 0.75, Acceptable >= 0.5. `LowConfidence` (< 70), `Garbled`
(ratio < 0.75 with 10+ checked words), `LittleText` (< 40 words unless a clean page ending a
sentence high on the page or starting low, i.e. chapter end/opener) and `Clipped` cap the grade
at Acceptable; no words or confidence < 50 is Poor.

## Testing helpers

Feature `testing` exposes `bocr_ocr::testing`: `Canvas` (draw text with the embedded DejaVu
Serif), `SyntheticPage` (6x9 in novel page builder: running header, corner/footer page number,
chapter heading, wrapped body) and `SAMPLE_PROSE`. The font and its license are in
`tests/fixtures/`. `tests/tesseract.rs` runs real Tesseract on rendered pages.
