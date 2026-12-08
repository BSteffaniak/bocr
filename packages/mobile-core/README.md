# bocr_mobile_core

Platform-neutral app core used by `bocr_mobile_ffi` and `bocr_cli`.

* `App`: library (books, review, corrections, text edits), reconstructed text, reading position,
  export, neural voices. Derived state (page order, gaps, issues) is recomputed from stored
  observations plus overrides and cached per book until the next write.
* `ScanSession`: preview analysis → `CaptureController` → stills → `Pipeline` (vision, OCR) →
  persistence → re-solve → `ScanEvent`s (polled by the UI). Keeps images only for the two best
  shots of each page.

`tests/end_to_end.rs` (ignored by default, run with `--release -- --ignored`) renders a
synthetic novel, "photographs" it out of order with a repeated spread and a skipped page, and
checks the solved order, the gap, the text and the exports.
