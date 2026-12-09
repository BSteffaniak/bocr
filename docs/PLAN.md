# bocr — Implementation Plan

Turn physical books into digital text you can read or listen to. You sweep a phone camera
over the pages, and the app works out what each page is, where it belongs, and whether the
capture was good enough. There is no shutter button and you don't have to scan in order.

Status: **implemented, pre-alpha** (2026-12-08). Every phase in §10 is built. Device tuning
on real books is next (see "Open work" at the end).

---

## 1. Decisions (from planning Q&A)

| Topic | Decision |
|---|---|
| Platform | Native Android: Kotlin + Jetpack Compose UI, with a Rust core exposed through **UniFFI** (same as bmux) |
| OCR | Tesseract 5.5.2 + Leptonica, built statically by **bcode's `bcode_tesseract_sys` / `bcode_tesseract_ocr`**. Android support and richer bindings are **added upstream in bcode**, and bocr depends on those crates |
| Image processing | **Leptonica** (background normalization, binarization, deskew, dewarp) + **pure Rust** (`image`, `imageproc`) for live detection and scoring. No OpenCV |
| Storage | **switchy_database** on SQLite, using typed queries only (no raw SQL), as bcode does |
| Ordering signals | Printed page numbers, text continuity, capture order, manual overrides. Combined into a single solver, not tried one after another |
| Scan styles | Handheld over an open two-page spread **and** one page at a time, chosen automatically per frame |
| Feedback | Live per-page overlay (good / processing / retry + reason), haptics, coverage bar |
| TTS | **Pluggable**: Android system TTS + on-device neural TTS behind one engine interface |
| Network | **Fully offline**. The app has no `INTERNET` permission. Neural voice models are imported from local files |
| Content | English prose (novels): single column, header/footer page numbers |
| Outputs | In-app reader (with TTS sync), Plain text / Markdown, EPUB, Searchable PDF |
| Images | Keep the **best frame per physical page**; discard the other candidate frames |
| Device | Modern flagship, **minSdk 29**, `arm64-v8a` (plus `x86_64` for the emulator) |
| Milestone | **The full feature set ships as one release.** It is built internally in the order given in §10 |

Defaults I chose (change any of them):
- Crate prefix `bocr_`, app id `io.bocr.android`, license MPL-2.0, edition 2024, version `0.0.1-alpha.0`.
- Two tessdata flavors bundled: `eng` **fast** for the instant header/footer pass and `eng` **best** for the final full-page OCR. They ship as APK assets (pinned + SHA-256 checked by the `fetchTessdata` Gradle task) and are copied to `filesDir/tessdata`. bcode's embedding is disabled with `BCODE_TESSDATA_PREFIX`.
- Neural TTS runs on **sherpa-onnx v1.13.8**, the last release that bundles espeak-ng. It is reached through a small hand-written binding to the C API that links the pinned prebuilt `libsherpa-onnx-c-api.so` and `libonnxruntime.so`, which adds about 26 MB per ABI. Voice packs are imported through the Android file picker, which keeps the app fully offline.
- Searchable PDF is generated in Rust with `pdf-writer`, as an image plus an invisible text layer. Tesseract's PDF renderer isn't used because it needs Leptonica image codecs, and bcode builds Leptonica with those disabled.

---

## 2. User experience

### 2.1 Scan screen (the core loop)
- A full-screen camera preview. The overlay outlines each detected page; spreads are split into left and right pages.
- Each page outline changes state:
  - **gray / dashed**: page found, not yet stable
  - **amber pulse**: stable, frame grabbed, processing
  - **green + badge** (`p. 142 ✓`): accepted, with a short haptic tick
  - **red + hint**: rejected, with the reason: *"Too blurry, hold still"*, *"Glare: tilt the phone"*, *"Page cut off: move back"*, *"Text too small: move closer"*, *"Hand covering text"*
  - **blue badge** (`p. 57 ↻`): already captured. Shows whether this shot improved it.
- **Coverage bar** along the bottom: a thin strip covering the page-number range seen so far. Captured pages are filled, gaps are hollow, low-quality pages are amber. Tap it to open Review.
- There is no shutter button. Capture triggers when the page has been stable for about 300 ms and the sharpness, glare and size checks pass. A manual "grab now" button is available for odd cases.
- **Pause / resume**: leaving the screen ends the *scan session*. The book stays open, and you can resume days later. Captures are durable the moment they are acknowledged.
- **Targeted rescan mode** opens from Review: *"Looking for p. 57"*. The overlay confirms when it finds that page and says whether the new shot replaced the old one.

### 2.2 Review screen
- A page grid in inferred order. Each tile shows a thumbnail, printed number and status chips:
  - ✅ good · ⚠️ low confidence · ❓ order uncertain · ⛔ missing (gap) · ▫️ likely blank/illustration
- The **Fix list** at the top collects everything that needs attention. *"Fix all"* runs targeted rescan through the list in order.
- Page detail screen:
  - The best image side by side with the OCR text, with low-confidence words highlighted. Tapping a word shows the image crop.
  - Actions: **Rescan**, **Choose a different shot** (only while candidates are still kept), **Edit text**, **Mark as blank/illustration**, **Exclude**, **Set page number**.
- **Manual reorder**: drag tiles. A user move becomes a *pinned constraint* that the solver respects. A pin never silently moves a page.

### 2.3 Library & Reader
- Library: books with cover (first good page or a cover capture), progress, and fix-list count.
- Reader: reflowable text built from the pages (dehyphenated, headers/footers removed, paragraphs joined across page breaks). Font, size, theme and margins are adjustable. Chapter navigation. Original page numbers appear as subtle margin markers.
  - Gaps appear inline as *"[p. 57 missing — tap to scan]"*.
- **Listen**: sentence highlighting during playback, then word highlighting where the engine supports it.
  - Controls: play/pause, speed, voice, sleep timer.
  - Background playback through a foreground `MediaSessionService` with lock-screen controls.
  - One shared resume position for reading and listening.
- Export from the book menu: TXT, Markdown, EPUB, PDF. Files are written through the system "Save as" dialog (SAF), so no storage permission is needed.

---

## 3. Architecture

```
┌──────────────────────────── apps/android (Kotlin/Compose) ────────────────────────────┐
│ CameraX: Preview + ImageAnalysis(720p, KEEP_ONLY_LATEST) + ImageCapture(full-res)     │
│ Scan/Review/Library/Reader UI · TtsEngine{System, Neural} · MediaSession service      │
└──────────────────────────────────────┬────────────────────────────────────────────────┘
                                       │ UniFFI (bocr_mobile_ffi, .so via cargo-ndk)
┌──────────────────────────────────────▼────────────────────────────────────────────────┐
│ bocr_mobile_core   — app facade: sessions, commands, event stream to UI                │
│  ├─ bocr_capture   — frame intake, stability, trigger, backpressure, job scheduling    │
│  ├─ bocr_vision    — quad detect, spread split, quality metrics, rectify, Leptonica    │
│  ├─ bocr_ocr       — engine pool, structured results, page-number & header parsing     │
│  ├─ bocr_ordering  — page identity clustering + order solver + gap/issue detection     │
│  ├─ bocr_text      — page→book text: dehyphenate, reflow, chapters, sentence segments  │
│  ├─ bocr_library   — switchy_database persistence + image store                        │
│  ├─ bocr_export    — txt / md / epub / pdf                                             │
│  └─ bocr_tts       — engine trait, sherpa-onnx neural engine (feature `neural-tts`)    │
│ bcode_tesseract_ocr / bcode_tesseract_sys (+ Leptonica)  — from ../bcode (git dep)    │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

Principles:
- **Event-sourced observations.** Every capture and its OCR result is an immutable observation. Page identity, order, gaps and the reconstructed text are *derived* from the observations plus the user's overrides, and can always be recomputed. Re-running OCR or improving the solver later never loses data, and scanning out of order or rescanning is never destructive.
- **The core is pure Rust and runs on desktop.** Everything except the camera and the UI runs in host tests and in a `bocr` dev CLI that replays recorded frame sessions. Most development happens there, not on the emulator.
- **Bounded interactive paths.** Frame intake uses a bounded drop-oldest queue, and the OCR queue has explicit backpressure (if the OCR backlog grows, the UI says *"processing…"* and stops triggering captures). This follows the bmux invariants.

---

## 4. Capture & vision pipeline

### 4.1 Two camera streams
- **Analysis stream** (~1280×720 YUV, ~15 fps). Only the Y plane is passed to Rust as grayscale bytes. It drives detection, stability and the overlay.
- **Still capture** (full sensor resolution) is triggered silently by Rust's *"capture now"* decision, through CameraX `ImageCapture` (`CAPTURE_MODE_MINIMIZE_LATENCY`, no sound). This is what gets OCR'd. At 720p a two-page spread gives an x-height of only ~6–8 px, which is too small for reliable OCR; full resolution gives ~25–40 px.

### 4.2 Per analysis frame (target < 25 ms on a flagship, done in Rust)
1. Downscale to about 480 px wide, then edge map (Canny) → contours → largest convex quads.
   - Fallback when the page fills the frame: estimate the text-block bounding box from connected components.
2. **Gutter and spread detection** (`gutter.rs`): every outline is searched for a gutter, not only spread-shaped ones: a text-free (possibly slanted) gap between two text blocks with spine shading or misaligned rows, or a shading valley before a blank page. The main page is cut there. A partly visible neighbour page is dropped unless its text is at least 30% as wide as the main page's (then it is its own Left/Right region); blank neighbours are always dropped. In real captures the neighbour strip was the main cause of garbled text (two columns read as one).
3. **Camera displacement** between consecutive frames, estimated by aligning row and column brightness profiles (`bocr_vision::estimate_shift`), plus the scene change left after compensating it. A plain frame difference cannot be used: on a text page a 2 px hand tremor changes most glyph edges (measured: region difference 13.8 for a 2 px shift, against the old "hold still" limit of 8).
4. Quality metrics for each region:
   - sharpness (variance of the Laplacian over the text area, normalized to a reference ink/paper contrast)
   - glare (fraction of clipped highlights)
   - edge clipping (quad touches the frame border)
   - estimated text height in still-capture pixels
   - occlusion (large dark blobs entering from the border)
5. **Hints** are either *blocking* (`HoldStill` for motion or gross blur, `TooDark`) or *advice* (glare, cut off, small text, a finger in the way). Only blocking hints prevent capture. Partial, glary or partly covered shots still add text, and are stitched with other shots of the page (§5.1).
6. **Capture controller** (`bocr_capture::CaptureController`), which ignores page-detection flicker:
   - *Steady*: displacement within a tremor (≤ 4 px per frame) and no scene change, held for 350 ms.
   - *Sharpest frame*: once steady, waits for a frame near the best sharpness seen while steady, at most 1.2 s.
   - *New view*: nothing captured yet, or since the last still the net displacement reached 15% of the frame width (panning to another part of the page or book) or the scene changed (a page turned).
   - *Re-shoot*: holding still over a view whose page is still partial or poor re-shoots it after 3 s, at most twice.
   - *Hand moved*: after a partial result, a much smaller scene change (a hand moving off the unread part) counts as a new view, so the next steady frame is captured at once.
   - *Warm-up*: no automatic capture in the first 1.2 s (the full-resolution stream is still settling focus and exposure).
   - *Photo check*: each still is compared with the preview frame that triggered it (page brightness and text density at 480 px); a mismatch (motion blur, unsettled exposure) drops it and re-arms the view. On the first real sessions it rejected exactly the 2 bad stills of 20.
   - Content fingerprints are **not** used to skip pages. Dense text pages hash alike, so a fingerprint match could hide a new page.
7. Emit `FrameFeedback { regions: [quad, state, hint, tip, label, missing, where_missing], steady }`. `missing` shades, on the live page, the parts no shot has read yet (from per-page coverage, §5.1), and the guidance line says where ("move your hand off the left side"). Region states are `Settling`, `Ready`, `Processing`, `Accepted` (page complete: move on), `Partial` (captured, show the rest) and `Rejected(hint)`. The scan screen turns this into one guidance line, and stills get an autofocus pass before capture.
8. **Diagnostics and the feedback loop** (on by default in debug builds, toggled in Settings): each session records every frame's metrics and decision, every still and the regions it was cut into, the rectified and OCR images, each shot's OCR result, what the user was told, and, once its OCR is done, the pages as stitched from all their shots. Debug builds paired by `scripts/android.sh share` send each finished session to a TLS receiver on the developer's machine (`target/feedback/inbox`); `bocr replay` re-runs a recorded session through the current code. See `apps/android/README.md`.

### 4.3 Per still capture (background worker pool)
1. Crop each region and apply perspective rectification (homography from the quad).
2. Leptonica:
   - `pixBackgroundNorm` (uneven lighting, page shading near the gutter)
   - `pixSauvolaBinarize`
   - `pixFindSkewAndDeskew`
   - **dewarp** (`dewarpaCreate` / `dewarpBuildPageModel` / `dewarpaApplyDisparity`). Leptonica's text-line dewarp model was designed for curved book pages.
3. **Quick pass** (feedback in under ~400 ms): `eng_fast` on the header and footer strips (top and bottom ~8%), using `SetRectangle`. This yields the printed page number plus a header fingerprint (running title or chapter name). The UI shows `p. 142` almost immediately.
4. **Full pass**: `eng_best` on the full page through the result iterator. Produces word, line and paragraph boxes, per-word confidence, and the text.
5. Page-level quality score:
   - mean word confidence
   - dictionary-hit ratio (bundled English word list, about 1 MB)
   - text coverage of the expected text block
   - whether a page number was found
   - The score maps to `Good / Acceptable / Poor`. Poor pages go on the fix list. If the full pass downgrades a page the quick pass had accepted, the UI gets a non-intrusive event (amber flash on the coverage bar and a double haptic).
6. Persist the observation, encode a grayscale JPEG of the rectified page (q≈88) and store it if it is the new best shot. The previous best for that page is deleted, unless the user picked it explicitly.

Engine pool: `max(1, cores − 2)` Tesseract handles, each with its own thread (handles are `Send`, not `Sync`), separate from the quick-pass engine so feedback never waits behind full OCR.

---

## 5. Page identity & ordering (`bocr_ordering`)

The ordering layer has to handle scans that arrive out of order, skipped pages, revisits and multiple shots of one page.

### 5.1 Identity: which observations show the same physical page?

**Hand-on-page capture** is a normal flow: rest a hand on the page, capture what is visible, move the hand onto the part already captured, capture again. Still processing masks hands and fingers (`ProcessedPage.occluded`, light and dark skin); OCR drops words under them and marks lines cut there (`OcrLine.cut_start`/`cut_end`); identity does not treat hand-cut lines as different text; fusion joins the visible parts. `bocr_ordering::page_coverage` says per page whether every line has been read cleanly in some shot (`done`) and where, in the latest shot, text is still unread.
- Text fingerprint: MinHash over word 5-shingles of the OCR body text, plus the parsed printed number and the header text.
- Two observations are the **same page** if their Jaccard similarity is ≥ 0.5, **or** they have the same printed number together with a compatible header and Jaccard ≥ 0.2. This tolerates bad shots.
- The result is a cluster of observations per physical page. The best shot gives the image and the base text.
- **Multi-shot fusion**: align lines across the shots in a cluster (edit-distance line alignment) and choose each line from the shot with the highest line confidence. This improves the text even when no single shot is perfect.

### 5.2 Ordering: where does each page go?
The order is solved as a **constrained sequence with confidence**, combining every signal at once:

| Signal | Strength | Notes |
|---|---|---|
| User pin / move | hard | Always respected. Conflicts between pins are shown to the user, never resolved silently. |
| Printed number | strong anchor | Arabic numerals plus roman numerals for front matter. Validated (below). |
| Recto/verso parity | medium | In a spread, the left page is even and the right page is odd. Used to catch misread numbers. |
| Text continuity | medium | Page A's end flows into page B's start: a trailing hyphen, a sentence left unfinished, a next page starting in lowercase, quote balance, and a small bigram model across the join. |
| Running header | weak/medium | Alternating book title / chapter title headers, chapter-change detection. |
| Capture adjacency | weak | Captured in the same spread, or one page turn apart. Used as a tiebreaker. |

Steps:
1. **Validate numbers.**
   - Fix common OCR confusions (`l→1`, `O→0`, `S→5`, `B→8`).
   - Reject numbers that conflict with parity, with spread partners (left + 1 = right), or with the monotonic trend of capture-adjacent pages.
   - Each surviving number gets a confidence.
2. **Anchor** the pages that have confident numbers.
3. **Place unnumbered pages** (chapter openers, front matter, misreads) between anchors. Insertion uses a score that combines continuity, capture adjacency and spread partners, maximized by DP over the small gaps between anchors.
4. **Detect issues**:
   - **Missing**: a number in the anchored range with no page. Classified as *likely text* (the neighbours don't connect) or *likely blank/illustration* (the neighbours connect directly; a single missing page between chapters).
   - **Uncertain order**: a page whose best placement barely beats the runner-up.
   - **Low quality**: a Poor page score, or individual paragraphs with very low confidence.
   - **Duplicate conflict**: two clusters claim the same number with different text.
5. The output is an `OrderedBook { pages: [PageSlot], issues: [Issue] }`. It is recomputed incrementally after each observation (the solver is fast for ~500 pages) and pushed to the UI.

The solver is a pure function of observations and overrides, so it gets **property tests**: generate a synthetic book, shuffle, drop, duplicate and corrupt captures, and assert the order is recovered and the gaps are reported.

---

## 6. Text reconstruction (`bocr_text`)

- Strip running headers, footers and page numbers, which are detected by position and repeat across pages.
- Join pages: dehyphenate across line breaks and page breaks (keep the hyphen in true compounds, checked against the dictionary). Merge a paragraph that continues across a page break.
- Paragraphs: decided by indentation, line-length and line-spacing cues from the line boxes.
- Chapters: a short centred line or a "Chapter N" / roman-numeral line at the top of a page, preceded by a page break with whitespace. Feeds the EPUB table of contents and reader navigation.
- Sentence segmentation (abbreviation-aware) produces stable `SegmentId`s for TTS and resume positions.
- User text edits are stored as overlays on a page's OCR text, so re-OCR doesn't silently discard them. Conflicts are flagged.

---

## 7. TTS (`bocr_tts` + Kotlin)

- Kotlin interface: `TtsEngine { voices(); speak(segments, from); pause(); setRate(); events: Flow<Progress> }`.
  - **SystemTtsEngine**: `android.speech.tts.TextToSpeech`. Utterance id = `SegmentId`, and `onRangeStart` drives word highlighting.
  - **NeuralTtsEngine**: Rust `bocr_tts` built on sherpa-onnx (Piper/VITS, Kokoro). It synthesizes PCM chunk by chunk, one or two sentences ahead, and Kotlin plays it through `AudioTrack`.
    - Voice packs (`.onnx` + tokens + espeak-ng data) are imported from a local file or zip through SAF into app storage.
    - Behind the cargo feature `neural-tts`, so the core builds without onnxruntime.
- Rust owns the *what* (segment queue, position) and Kotlin owns the *playback* (audio focus, MediaSession).

---

## 8. Exports (`bocr_export`)

- **TXT / Markdown**: reconstructed text. Markdown adds `#` chapter headings, with optional `<!-- p. 57 -->` page markers.
- **EPUB 3**: one XHTML file per chapter, nav/TOC, metadata (title and author entered by the user), and the cover image. Zip written with the `zip` crate. Validated in tests with epubcheck where it's available.
- **Searchable PDF**: `pdf-writer`. Each page embeds the stored JPEG and adds an invisible text layer (render mode 3) positioned from the word boxes, so search and selection work.

---

## 9. Persistence (`bocr_library`, switchy_database)

Tables (migrations from day one; each migration preserves data):

- `books` (id, title, author, created_at, cover_page_cluster_id, settings_json)
- `scan_sessions` (id, book_id, started_at, ended_at)
- `observations` (id, book_id, session_id, seq, captured_at, region_side, quad, frame_metrics_json, image_path NULL, quality, superseded)
- `ocr_results` (observation_id, pass{quick,full}, engine_version, tessdata, text, words_blob, mean_conf, header_text, footer_text, printed_number, number_conf)
- `page_clusters` (id, book_id), `cluster_members` (cluster_id, observation_id, similarity)
- `order_overrides` (id, book_id, cluster_id, kind{pin_after,pin_before,set_number,blank,exclude}, arg, created_at)
- `text_edits` (id, cluster_id, base_hash, range, replacement)
- `reading_positions` (book_id, segment_id, char_offset, updated_at)
- `voices` (id, engine, name, path, settings)

Images: `filesDir/books/<book_id>/pages/<observation_id>.jpg`, outside the database.
Derived state (`OrderedBook`, reconstructed text) is cached in a `derived_cache` table keyed by an input hash, and is always rebuildable.

---

## 10. Workspace layout & build order

```
bocr/
├── Cargo.toml                # [workspace.package], [workspace.dependencies], profiles incl. `mobile`
├── flake.nix / flake.lock    # default + `android` dev shells (copied from bmux: SDK 36, NDK 29, cargo-ndk, JDK 21)
├── AGENTS.md / INVARIANTS.md # adapted from bmux/bcode
├── clippy.toml taplo.toml deny.toml clippier.toml .cargo/config.toml .config/nextest.toml .envrc .editorconfig
├── scripts/android.sh        # start/install/test/screenshot/release-apk (adapted from bmux)
├── xtask/                    # fixtures generation, eval harness, architecture checks
├── packages/
│   ├── vision/  (+ models/)  bocr_vision, bocr_vision_models
│   ├── ocr/                  bocr_ocr
│   ├── capture/              bocr_capture
│   ├── ordering/ (+ models/) bocr_ordering, bocr_ordering_models
│   ├── text/                 bocr_text
│   ├── library/ (+ models/)  bocr_library, bocr_library_models
│   ├── export/               bocr_export
│   ├── tts/                  bocr_tts
│   ├── cli/                  bocr_cli  (desktop: replay sessions, run pipeline on image folders, export)
│   ├── mobile-core/          bocr_mobile_core
│   └── mobile-ffi/           bocr_mobile_ffi  (cdylib, UniFFI, src/bin/uniffi-bindgen.rs)
├── apps/android/             # Kotlin/Compose; Gradle tasks buildAndroidFfiLibs + generateUniffiKotlinBindings (from bmux)
├── fixtures/                 # public-domain synthetic + recorded sessions (see §11)
└── docs/
```

Conventions carried over from bmux and bcode:
- Every dependency goes in `[workspace.dependencies]` (`default-features = false`).
- Per-crate `fail-on-warnings` feature, with the clippy pedantic/nursery/cargo header.
- `switchy_*` crates for time, fs, random and logging, so pipelines are deterministic in tests.
- `switchy_log` with dot-namespaced events.
- FFI types use the `*Ffi` suffix and a `MobileFfiError` mapped from core errors.
- bcode is consumed as a **git dependency pinned to a rev** (`deny.toml` allows `github.com/BSteffaniak/bcode`). For co-development, use a local, uncommitted `[patch."https://github.com/BSteffaniak/bcode"]` in `.cargo/config.toml` pointing at `../bcode` (see the comment in `Cargo.toml`).

### Build order (shipped together, built in this sequence)

**Phase 0: bcode upstream work** (in `../bcode`, as its own PRs)
1. `tesseract-sys` Android cross-compile:
   - Detect `CARGO_CFG_TARGET_OS=android` and link `c++_shared` (bundled into the APK, as bmux already does) or `c++_static`.
   - Pass the NDK `CMAKE_TOOLCHAIN_FILE`, `ANDROID_ABI`, `ANDROID_PLATFORM` and `ANDROID_STL` to both cmake builds.
   - Verify NEON / `HAVE_NEON` for arm64.
   - Replace host `cfg!()` checks with `CARGO_CFG_*` where they matter.
2. tessdata: support **fast + best** flavors, selected per language and flavor. Today `tessdata.best` is hard-coded.
3. Bindings:
   - Tesseract: `SetImage2` (Pix), `SetSourceResolution`, `SetRectangle`, `GetIterator`, the result/page iterator APIs (word, line and paragraph boxes and confidences), `MeanTextConf`, `Clear`.
   - Leptonica: Pix create/destroy/from-raw, `pixScale`, `pixBackgroundNorm`, `pixSauvolaBinarize`, `pixFindSkewAndDeskew`, and the dewarp APIs.
   - Possibly as a new safe crate `bcode_leptonica`.
4. Make the `bcode_plugin_sdk` dependency of `bcode_tesseract_ocr` optional through a feature, keeping the Android build slim.
5. bcode CI: add a `cargo ndk -t arm64-v8a check -p bcode_tesseract_ocr` job.

**Phase 1: Skeleton & spike**
- Workspace scaffold, flake android shell, AGENTS/INVARIANTS, CI.
- `bocr_mobile_ffi` that OCRs a still image on the emulator and on the phone through UniFFI. **Gate**: the `.so` size, the timing for `eng_fast` and `eng_best` on a full page, and correct output.

**Phase 2: Vision + OCR on desktop**
- `bocr_vision` (detection, split, metrics, rectification, Leptonica cleanup and dewarp) and `bocr_ocr` (pool, structured results, page-number parsing).
- `bocr_cli` + fixture harness reporting CER/WER per stage.

**Phase 3: Identity, ordering, storage**
- `bocr_ordering` with property tests; `bocr_library` with schema and migrations; `bocr_text` reconstruction.

**Phase 4: Live capture**
- `bocr_capture` state machine and scheduler; `bocr_mobile_core` event stream.
- Android CameraX dual-stream integration; scan screen overlay, haptics, coverage bar; pause/resume.
- Debug-build **session recorder** (dumps analysis frames and stills) for desktop replay.

**Phase 5: Review & repair**
- Review grid, fix list, page detail, targeted rescan, drag reorder with pins, mark blank/exclude/set number, text edits.

**Phase 6: Reader & listening**
- Reader UI and chapters.
- System TTS engine with highlighting, MediaSession service, resume position.

**Phase 7: Exports**
- TXT/MD/EPUB/PDF and the SAF save flow.

**Phase 8: Neural TTS**
- sherpa-onnx cross-compile (onnxruntime for Android), the `bocr_tts` neural engine, voice-pack import and voice picker.

**Phase 9: Hardening**
- Thermal and battery profiling (throttle the analysis rate as the device heats up), long-session soak (a 400-page book), crash-safe resume, release signing and APK packaging through `scripts/android.sh release-apk`.

---

## 11. Testing & evaluation

- **Synthetic fixtures** (xtask):
  - Render public-domain novel text (Project Gutenberg) into paperback-style pages with running headers and numbers.
  - Warp them: perspective, cylindrical page curl, two-page spreads with a gutter, blur, glare, uneven lighting, thumbs.
  - The ground truth is known, which allows CER/WER, page-number accuracy and ordering accuracy as numeric metrics in CI.
- **Recorded sessions**: real scans of your own books, captured with the debug recorder and kept **locally and gitignored** because of copyright. Replayed through `bocr_cli` as an end-to-end regression and quality-tracking suite.
- **Unit tests and property tests (proptest)** for the ordering solver, the identity clustering, dehyphenation and page-number parsing.
- **Snapshot tests (insta)** for reconstructed text and EPUB/Markdown output.
- **Android**: instrumented tests (FFI smoke, DB migration, export through SAF), plus `scripts/android.sh screenshot` checks for UI changes, following the bmux AGENTS rules.
- **Performance budgets** (tracked on the device): analysis frame < 25 ms p95, quick-pass feedback < 400 ms p95, full OCR < 3 s per page (eng_best), APK < 60 MB without neural voices.

---

## 12. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Strong curl near the gutter on thick books | Leptonica dewarp. Text-height-aware hints (*"flatten the book / move closer"*). Single-page mode crops out the curl. |
| Page numbers misread or absent | Validated by parity, spread partners and trend. Continuity fallback. Shown as "order uncertain", never silently wrong. |
| Full-resolution OCR throughput while sweeping quickly | Quick pass for instant feedback; full OCR queued with backpressure. The "processing…" state is visible. |
| Hand or thumb occluding text | Occlusion metric. The fusion step takes the unoccluded lines from another shot. |
| Tesseract/Leptonica NDK cross-build surprises | Phase 0/1 spike is a hard gate before the feature work. |
| sherpa-onnx + onnxruntime size and complexity | Isolated behind `neural-tts` and done last. System TTS is complete before it. |
| Storage growth | One JPEG per page (~300–500 KB): roughly 150–200 MB for a 400-page book. Option to drop images after export. |
| Thermal throttling on long sessions | Adaptive analysis fps, and full OCR pauses while the camera is idle. |

---

## 13. Open work (after the first build)

- **Tune on real phone captures.** Use the scan diagnostics (§4.2, item 8) together with `bocr ingest`. Thresholds to tune:
  - vision: `min_sharpness`, the glare and occlusion levels, the gutter detection, and `max_shift_px`.
  - ocr: the margin zones.
  - capture: `steady_shift_px`, `steady_change`, `moved_fraction`, `settle_ms` and `min_text_density`.
- **bcode cmake reconfigure.** When `bcode_tesseract_sys`'s build script re-runs over an existing build directory with a different compiler name (`cc` vs `gcc`, e.g. a build outside the dev shell), cmake wipes its cache. Tesseract then cannot find Leptonica, or Leptonica's install falls back to `/usr/local`. Workaround: delete `out/static-*/{leptonica,tesseract}/build`. Fix: make reconfiguring idempotent in bcode (pin the compiler, or a fresh build dir per compiler).
- **Add line geometry to `FusedLine`.** Put a bbox and indent on it, so paragraph, chapter and scene-break detection can use layout rather than only text cues.
- **Pass better hints to the ordering solver:**
  - top-k page-number alternatives from OCR, instead of guessing digit confusions;
  - a chapter-opener hint;
  - an exposed label confidence.
- **Release APK on a phone.** CI signs and publishes it (`release.yml`), and the x86_64 release build launches and reaches the Rust core on the emulator (R8 keeps JNA/UniFFI). Still to do: neural voice import and playback with the release build on a device.
