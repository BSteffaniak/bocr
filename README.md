# bocr

Scan physical books with your phone and read or listen to them. You sweep the camera over the
pages (open two-page spreads or one page at a time); there's no shutter button. bocr decides when
a page is steady enough to capture and OCRs it on-device with Tesseract. It works out which captures
show the same page and puts the pages in order using printed page numbers, text flow, the order
you scanned in and your own corrections, so scanning out of order or going back is fine. It also
flags missing or hard-to-read pages for a quick rescan.
The result is a reflowable book with an in-app reader, text-to-speech (Android system voices or
on-device neural voices), and TXT / Markdown / EPUB / searchable-PDF export. Everything runs
offline.

* Product and architecture: [`docs/PLAN.md`](docs/PLAN.md)
* Conventions for contributors and agents: [`AGENTS.md`](AGENTS.md)
* Android app: [`apps/android`](apps/android/README.md)

## Layout

| Crate | Purpose |
| --- | --- |
| `packages/vision` | Live page detection, spread split, quality hints, rectify/deskew/dewarp (Leptonica) |
| `packages/ocr` | Tesseract engine pool, fast margin pass, page-number parsing, quality grading |
| `packages/capture` | Capture state machine (when to take a still) and bounded background pipeline |
| `packages/ordering` | Same-page clustering, multi-shot fusion, page order solver, gaps and issues |
| `packages/text` | Page → book text: dehyphenation, paragraphs, chapters, sentences, anchors |
| `packages/export` | Plain text, Markdown, EPUB 3, searchable PDF |
| `packages/library` | SQLite persistence (switchy_database) and page image store |
| `packages/tts` | Neural voices via sherpa-onnx (`neural-tts` feature), voice import |
| `packages/lexicon` | Embedded English word list |
| `packages/mobile-core` | App facade used by the mobile apps and the CLI |
| `packages/mobile-ffi` | UniFFI bindings (Kotlin) |
| `packages/cli` | `bocr` desktop CLI: run the pipeline on photos, inspect, export |
| `packages/*/models` | Shared data types per domain |

Tesseract and Leptonica come from bcode's `bcode_tesseract_ocr` (static build from checksummed
sources, Android NDK support).

## Develop

```sh
nix develop                     # Rust toolchain, cargo tools
cargo test --workspace
cargo test -p bocr_mobile_core --release --test end_to_end -- --ignored   # real-OCR pipeline test

# Desktop pipeline on your own photos
cargo run --release -p bocr_cli -- --library /tmp/lib ingest --book "My Book" photos/*.jpg
cargo run --release -p bocr_cli -- --library /tmp/lib overview --book 1
cargo run --release -p bocr_cli -- --library /tmp/lib export --book 1 --format epub --out book.epub

nix develop .#android           # + Android SDK/NDK, cargo-ndk, emulator
scripts/android.sh start && scripts/android.sh install
```
