# bocr_capture

Live capture for bocr.

* `CaptureController` turns analysis frames (`bocr_vision_models::FrameAnalysis`) into overlay states
  and "take a still now" requests. It waits for a steady, problem-free view (`settle_ms`), never
  recaptures a view it just captured or a page it already has in good quality, recaptures pages
  it has only in poor quality, re-arms after a page turn, and holds captures back while too many
  stills are pending. It is pure and deterministic: time comes from frame timestamps.
* `Pipeline` processes stills on background threads. A still stage cuts and cleans the pages,
  runs the fast margin pass, then persists through the `PageSink`. Full-OCR workers then read each
  page. Queues are bounded: `submit` returns `Busy` instead of growing.

Stages (`PageProcessor`, `PageReader`, `PageSink`) are traits; `bocr_mobile_core` wires the
real vision, OCR and storage.
