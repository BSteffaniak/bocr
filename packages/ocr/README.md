# bocr_ocr

Tesseract engine pool, page-number parsing and page quality grading for bocr.

## API

* `OcrPool::new(OcrConfig)`: `Send + Sync`; engines are created lazily and reused.
  * `quick_read(&GrayImage, ppi) -> QuickReading`: fast engine only, top/bottom 10% strips.
    Each strip is passed to Tesseract as a sub-slice of the page buffer (no copy) in sparse-text
    mode, with a single-block retry when no number is found. ~40-90 ms per page on a desktop
    host (release).
  * `full_read(&GrayImage, ppi, &FrameMetrics) -> PageReading`: best engine, PSM Auto,
    then `interpret`. ~2-2.5 s for an 1800x2700 page on the host.
  * `full_ocr` (OCR only), `warm_up` (create engines ahead of time), `workers`.
* `OcrConfig { tessdata_dir, fast_language, best_language, workers }`: `None` tessdata uses
  the embedded `eng` (tessdata_best). On Android use `fast_language = "eng_fast"` with a
  tessdata directory. `workers` defaults to `max(1, cores - 2)`.
* Pure functions: `interpret(PageOcr, &FrameMetrics)`, `parse_page_number(&str)`,
  `grade(&PageOcr, body_lines, has_number, &FrameMetrics)`.

## Pool

`workers` full engines are checked out of a `Mutex<Vec<_>> + Condvar` (created on demand,
callers block while all are busy). One separate fast engine serves `quick_read`, so feedback
never waits behind full pages.

`SetRectangle` is not used: with the bundled Tesseract 5.5.2 LSTM engine it found the right
boxes but recognized garbage (confidence 0). Strips are passed as row sub-slices instead.

## Header/footer and page number (`interpret`)

1. Lines are grouped into rows by vertical overlap (a centred title and a corner number in
   separate Tesseract blocks form one row).
2. Up to two rows per side are margins when their centre is in the top/bottom 10% of the page,
   they have at most 12 words, and the distance to the nearest body row is at least 1.5 median
   line pitches (1.2 for rows of up to 8 words, 1.0 for a bare page number).
3. A page number is a margin token that parses and is alone on its row or at its outer end
   (first word on the left third, last word on the right third), not after
   `chapter/part/book/section/volume/act`. Confidence =
   `(0.3 + 0.7 * ocr) * plausibility * position`; position is 1.0 (alone) / 0.95 (row end),
   times 0.75 when parity disagrees with the side (left/verso pages are even). Candidates below
   0.2 are dropped; the best across header and footer wins and is removed from the
   header/footer text.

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
