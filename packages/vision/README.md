# bocr_vision

Live page detection, quality scoring and page image cleanup for bocr.

## API

* `FrameAnalyzer::new(AnalyzerConfig)` / `analyze(&GrayImage, timestamp_ms) -> FrameAnalysis` /
  `reset()`: per analysis frame (already upright). Finds the page (or the left and right pages of
  a spread), measures quality, fingerprints the content and derives `CaptureHint`s. About 8 ms
  for a 1280x720 frame in release on a desktop CPU.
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
* **Text-block fallback**: used when there is no page-sized bright region, or when the paper fills
  the whole frame. The region is the padded 2nd–98th percentile bounding box of text-like
  components. Without text, the frame inset by 2% is used.
* **Spread**: checked when outline aspect is between 1.15 and 2.2, or when two paper components
  were merged. The outline is rectified and two column profiles are taken: brightness and ink.
  A gutter is either a brightness valley at least 10 levels below *both* side bands, or a
  text-free band (ink below 20% of the sides). The valley is searched in 38–62% of the width.
  The split line runs between the valley positions in the top and bottom halves, so a tilted
  gutter is followed.
* **Metrics** are computed on the rectified region at analysis resolution:
  * Ink is any pixel darker than 88% of its local mean.
  * Text-like components are ink components at most 8% of the region height that don't touch
    the border.
  * `sharpness`: variance of the Laplacian over text cells.
  * `glare_fraction`: share of pixels at or above 250.
  * `text_density`: share of cells that contain text.
  * `occlusion`: dark blobs (below 70% of the 85th-percentile paper level), at least 2% of the
    area and 10% of the side, entering from a border other than the gutter.
  * `text_height_px`: median component height, measured on a full-resolution centre patch of the
    *frame* (at most 256 px) and expressed in frame pixels.
  * `motion`: mean absolute difference from the previous downscaled frame inside the region's
    bounding box.
* **Hints** (thresholds are in `AnalyzerConfig`):
  * `HoldStill`: motion above 6, or sharpness below 1000 when there is text.
  * `ReduceGlare`: glare above 1%.
  * `MoveBack`: a corner within 1.5% of the frame border.
  * `MoveCloser`: `text_height_px * still_width(4000) / frame_width` is below 18.
  * `Occluded`: occlusion above 3%.
  * `TooDark`: mean brightness below 70.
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
hand, a cut-off page, tiny text, darkness and a page that fills the frame. To print timing:

```sh
cargo test --release -p bocr_vision --test scenes -- --ignored --nocapture
```
