# bocr_vision

Live page detection, quality scoring and page image cleanup for bocr.

## API

* `FrameAnalyzer::new(AnalyzerConfig)` / `analyze(&GrayImage, timestamp_ms) -> FrameAnalysis` /
  `reset()`: per analysis frame (already upright). Finds the page (or the left and right pages of
  a spread), measures quality, fingerprints the content and derives `CaptureHint`s. About 5 ms
  for a synthetic 1280x720 frame and 14 ms for a real 720x1280 portrait preview, in release on
  a desktop CPU.
* `detect_pages` / `detect_pages_with(image, &AnalyzerConfig) -> PageDetection`: outline and
  spread split only.
* `process_still(still, regions, &ProcessConfig) -> Vec<ProcessedPage>`: rectify each region of
  a full-resolution still, then clean it for OCR with Leptonica. If `regions` is empty, the pages
  are detected on the still.
* `region_metrics`, `rotate`, `downscale` (area average), `encode_jpeg`, `decode_image`,
  `hamming`, `touches_border`.

## Algorithms

* **Outline**: the frame is downscaled to 480 px, then to 240 px for segmentation. Otsu threshold
  for bright paper, morphological close (radius w/60), then open, then 4-connected components.
  The largest component is kept, together with a second page-sized component when it sits beside
  it (a gutter can split the paper mask). Corners come from the diagonal extremes of the
  boundary, refined by fitting a total-least-squares line to each side.
* **Region sides** (`edges.rs`): every region of `detect_pages` / the analyzer, and every
  region given to `process_still` (re-checked on the still: the camera moves between preview and
  still), is examined in a band across its left and right side (30% of the width each way, 4
  horizontal bands, text = printed components on paper, columns outside the image ignored).
  Per band:
  * facing text leaking in (a block of print right at the side, then a gutter gap of >= 1.2% of
    the width, then the main text): the side moves inwards into the middle of that gap;
  * cut letters, or text closer than `EDGE_MARGIN` (2% of the width, ~1.5 x-heights; OCR counts
    lines touching the image border as cut): the side moves outwards to keep that margin of
    paper, but at most to the middle of the gap before facing text (a block >= 2% wide; crease
    and shadow lines are narrower).
  A straight side meets all bands (never cutting or crowding text wins over a scrap of the
  facing page), held flat beyond the bands that asked; a need in only the lower or upper half
  pivots the side on the other end. `check_edges(image, quad)` reports per side the cut lines,
  the paper margin left and whether facing text is inside; `cut_text_lines` the cut lines.
* **Gutter ranking**: a gap next to real facing text (>= 3% of the main text mass) is a gutter
  when it is wide (>= 3%), the lines don't continue across it, or the spine is shaded at least
  4.5 levels; it always outranks a shading valley on the other side (hand shadow, curl).
* **Text-block fallback**: used when there is no page-sized bright region, or when the paper fills
  the whole frame. The region is the padded 2nd–98th percentile bounding box of text-like
  components. Without text, the frame inset by 2% is used.
* **Gutter** (`gutter.rs`): every outline is searched, because a page framed alone usually shows
  part of its neighbour at one side, and the paper mask merges both. The outline is rectified at
  most 320 px wide. Text-like components give a column text profile in 8 horizontal bands; the
  paper level (60th percentile per column) is taken in 4 bands.
  * Neighbour with text: the bands are sheared (up to 8% of the width over the height, the
    gutter is often slanted) and the shear opening the widest text-free gap between the main
    text block (largest text mass) and another block is used. The gap counts as a gutter when
    the paper is shaded at least 10 levels near it, or when the text rows on both sides do not
    correlate (> 0.3 means lines continue across, i.e. one page), or when the gap is at least
    3% of the outline wide (no full-height gap exists inside a single-column page).
  * Blank neighbour: in the margin between the main text block and the outline edge, the paper
    column that is darkest relative to both sides (10 levels below the main page's paper, 3
    below the far side) in each band; a line is fitted through the bands that agree.
  * The main page is cut at the gutter. The neighbour becomes a region of its own (`Left` and
    `Right`, `is_spread`) only when its visible text is at least 65% as wide as the main text
    block; otherwise it is dropped. A real spread is the case where both sides hold a full page.
  * Without enough text, the old central check is used: outline aspect between 1.15 and 2.2 (or
    two merged paper components) and a brightness valley or text-free band in 38–62% of the
    width.
* **Metrics** are computed on the rectified region at analysis resolution:
  * Ink is any pixel darker than 88% of its local mean.
  * Text-like components are ink components at most 8% of the region height that don't touch
    the border.
  * `sharpness`: variance of the Laplacian over text cells.
  * `glare_fraction`: share of pixels at or above 250.
  * `text_density`: share of cells that contain text.
  * `occlusion`: share of the text block hidden by occluders (see **Occluders**).
  * `text_height_px`: median component height, measured on a full-resolution centre patch of the
    *frame* (at most 256 px) and expressed in frame pixels.
  * `motion`: mean absolute difference from the previous downscaled frame inside the region's
    bounding box.
* **Hints** (thresholds are in `AnalyzerConfig`):
  * `HoldStill`: camera shift above 8 frame px, or sharpness below 120 when there is text
    (gross blur only: on real previews sharpness tracks text size and zoom, not focus; steady
    frames of two recorded sessions fall below 120 in 0.6-0.7% of cases, below the old 600 in
    14-30%).
  * `ReduceGlare`: glare above 1%.
  * `MoveBack` (`clipped`): the page's *text* runs off the frame: at least 5 printed components
    (darker than 72% of their surroundings, text-sized) within 1.5% of a frame border, inside the
    page and spread over at least 25% of the page along that border. Paper (margins, the book
    edge, the neighbouring page) reaching the border does not count, nor do a ring or finger
    creases.
  * `MoveCloser`: `text_height_px * still_width(4000) / frame_width` is below 18.
  * `Occluded`: occlusion above 5%.
  * `TooDark`: mean brightness below 70.
* **Occluders** (`occlusion.rs`; hands, fingers, anything in front of the page): the region (at
  most 320 px wide for stills) is divided into cells of 1/48 of its width. Per cell: does it hold
  printed text, and the mean tone of its non-ink pixels. Cells with print are certainly paper, so
  the paper level expected at every cell is interpolated from nearby text cells. A blank cell
  deviates when its tone differs from that by 14 levels (skin is darker in shadow and often
  brighter where lit). Seeds are deviating components inside the text block (where blank paper
  is only word and paragraph gaps, which match the paper tone); they grow through cells
  deviating by 7 levels inside the block and 14 in the margins. Only the part where text lines
  run (per-row text span of nearby rows) is kept. Dropped: thin lines; components lying mostly
  along a page edge (background at a corner); components with more than 75% of their cells next
  to print (blurred print, shading over the text: a hand is a solid blob, mostly away from
  print); and narrow bands (at most 1/5 of the width, at least 40% of the text height) with more
  than 40% next to print (gutter or curl shading, the dark margin beside the line starts); gaps are closed and holes
  filled. `ProcessedPage::occluded` gets one box per horizontal strip (1/16 of the height) of
  each occluder, grown by one cell, in pixels of `gray`.
* **Fingerprint**: a dHash (9x8) of the region's ink mask with a 3% inset. Using the ink mask
  instead of brightness ignores gutter shading and lighting.
* **Stills**: steps run in this order:
  1. Homography rectification at the quad's size (height capped at `max_page_height`).
  2. Leptonica deskew.
  3. Leptonica dewarp, applied to the grayscale page.

  The result is stored as `gray`. `ocr_input` is derived from `gray` with photometric steps only:
  background normalization, then Sauvola binarization (optional). Both images therefore have
  identical geometry, so OCR boxes can be overlaid on `gray`. A Leptonica step that fails or
  changes the size is skipped and logged. `estimated_ppi` is the page height divided by 6.9 in.

## Tests

`tests/scenes.rs` renders synthetic scenes procedurally (`tests/support`). The scenes have a
textured background, pages under perspective, word-blob text, gutter shading, blur, glare, a
hand, light and dark fingers, partly visible neighbouring pages (with text or blank), a cut-off
page, tiny text, darkness and a page that fills the frame. To print timing:

```sh
cargo test --release -p bocr_vision --test scenes -- --ignored --nocapture
```

`tests/recorded.rs` checks gutters, clipping and hand masks on a real recorded session
(`fixtures/recorded/marriage-family-life/session-1`, not in the repository; the tests are
ignored and skip when it is absent):

```sh
cargo test --release -p bocr_vision --test recorded -- --ignored --nocapture
```
