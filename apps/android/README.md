# bocr for Android

Native Kotlin + Jetpack Compose app over the Rust core (`packages/mobile-ffi`, UniFFI).
You sweep the phone over a book; the core decides when a page is steady and sharp enough
and asks the app for a full-resolution still. There is no shutter button. Everything runs
on the device: the app has no `INTERNET` permission.

## Build, run, test

Everything goes through `scripts/android.sh`, which enters `nix develop .#android`
(SDK 36, build-tools 36.0.0, NDK 29.0.14206865, cargo-ndk, JDK 21) when needed and builds
for the emulator ABI (`BOCR_ANDROID_ABI`, x86_64 on x86 hosts).

```sh
scripts/android.sh start                 # boot the bocr-dev emulator (headless, AVD in target/android/avd)
scripts/android.sh install               # build the debug app (Rust core included) and install it
scripts/android.sh launch                # start it; `launch reader/1`, `launch scan/1` open a screen (debug)
scripts/android.sh screenshot            # PNG path under target/android/screens
scripts/android.sh ui | tap --text T | type TEXT | key BACK | wait --text T
scripts/android.sh logcat                # app log + crash buffer
scripts/android.sh unit-test             # JVM tests (src/test), no device
scripts/android.sh test                  # instrumented tests (src/androidTest) on the emulator
scripts/android.sh release-apk DIR       # signed arm64 release APK (key: `keystore` or BOCR_ANDROID_KEYSTORE*)
scripts/android.sh share                 # paired debug APK for the phone (QR) + feedback receiver
scripts/android.sh feedback status       # receiver state and the latest uploads
scripts/android.sh stop
```

## Feedback loop: real scans back to this machine

`scripts/android.sh share` builds the debug app paired with a receiver it starts on this
machine (`scripts/feedback-receiver.py`, port 3131, `scripts/android.sh feedback status`).
After each scan session's OCR is done, the debug app sends that session over the LAN; if this
machine isn't reachable it keeps it and retries on the next app start, the next scan, or
Settings → Scan diagnostics → Send now. "Report a problem" on a page (and "Note" in Settings)
sends a note with the page's text and shots.

Each upload lands unpacked in `target/feedback/inbox/<time>-session-<id>/` with a
`SUMMARY.txt`: every still, the regions it was cut into, the rectified and OCR images, each
shot's OCR reading, every frame's measurements and on-screen state, what the user was told,
and the pages as stitched from all their shots. `bocr replay <session dir>` re-runs those
stills through the current code and compares the pages with the recording.

Security: TLS to a self-signed certificate the app pins by SHA-256, plus a bearer token, both
made once in `~/.config/bocr/feedback` and baked into the debug APK; the receiver confines
every upload to its own folder. Release builds have no network permission and no pairing.

## Signed builds and releases

Release APKs are signed with one key, kept outside the repository
(`~/.config/bocr/android/release.jks`, made by `scripts/android.sh keystore`). Every
release must be signed with it, or Android refuses to install it over an earlier one, so
back up both the keystore and its password file.

CI reads the key from two repository secrets:

| Secret | Value |
|---|---|
| `BOCR_ANDROID_KEYSTORE_BASE64` | `base64 -w0 ~/.config/bocr/android/release.jks` |
| `BOCR_ANDROID_KEYSTORE_PASSWORD` | `cat ~/.config/bocr/android/release.password` |

* `.github/workflows/android.yml`: on pushes, lints the Android core, runs the JVM and
  emulator tests, and builds the signed arm64 APK (artifact `bocr-android-<branch>`, kept
  30 days). Pull requests have no secrets and build the same APK unsigned.
* `.github/workflows/release.yml`: pushing a tag `v<semver>` builds the signed APK and
  publishes it with its `SHA256SUMS` on a GitHub release (a `-suffix` makes it a
  prerelease). `scripts/android-release-qr.sh` then puts an "Install on Android" QR code
  at the top of the release notes: scanning it on a phone downloads that APK. A manual run
  builds the APK without publishing.

The version code is the commit count, so a later build always updates an earlier one.

`BOCR_CARGO_TARGET_DIR=/path` makes the script build Rust into its own target directory
(the dev shell otherwise sets `CARGO_TARGET_DIR` to `target/nix/...`).

Directly with Gradle (inside `nix develop .#android`, from `apps/android`):

```sh
./gradlew -Pbocr.android.abis=x86_64 generateUniffiKotlinBindings :app:assembleDebug
./gradlew -Pbocr.android.abis=x86_64 :app:testDebugUnitTest
./gradlew -Pbocr.android.abis=x86_64 :app:connectedDebugAndroidTest
```

### Gradle tasks (root `build.gradle.kts`)

| Task | What it does |
|---|---|
| `buildAndroidFfiLibs` | `cargo ndk -t <abi> -P 29 build -p bocr_mobile_ffi` per ABI in `bocr.android.abis` (default `arm64-v8a`) into `generated/jniLibs`, keeps `libbocr_mobile_ffi.so` (+ `bocr.android.extraFfiLibs`, e.g. a future `libonnxruntime.so`) and copies the NDK `libc++_shared.so`. Sets `BCODE_TESSDATA_PREFIX=/nonexistent` so Tesseract does not embed traineddata. `-Pbocr.android.cargoRelease=true` (and any Release build) uses the `mobile` cargo profile. |
| (neural TTS) | `-Pbocr.android.neuralTts` (default `true`) builds with `--features neural-tts` and copies `libsherpa-onnx-c-api.so` + `libonnxruntime.so` from `~/.cache/bocr/sherpa-onnx/v1.13.8/<triple>/` (or `$BOCR_SHERPA_ONNX_CACHE/v1.13.8/<triple>`) into each ABI's jniLibs; `=false` builds without them. |
| `cargoBuildMobileFfi` | Host build of the crate and its `uniffi-bindgen`. |
| `generateUniffiKotlinBindings` | `uniffi-bindgen generate --metadata-no-deps --library <host .so> --language kotlin` into `app/src/main/java/uniffi/` (gitignored). The cargo target directory comes from `cargo metadata`, so `CARGO_TARGET_DIR` is honored. |
| `fetchTessdata` | Downloads `eng.traineddata` (tessdata_best @ `e12c65a9…`) and `eng_fast.traineddata` (tessdata_fast `eng` @ `87416418…`) into `generated/assets/tessdata/`, verifying pinned SHA-256s; skipped when the cached files match. |

`preBuild` depends on `buildAndroidFfiLibs`, `generateUniffiKotlinBindings` and
`fetchTessdata`, so a plain `assembleDebug` is enough. `abiFilters` follow
`bocr.android.abis`, so an APK never carries JNA libraries for an ABI the core lacks.

**Errors.** `BocrFfiError` variants carry a `detail` field (not `message`, which would clash
with `Throwable.message` in the generated Kotlin).

## Architecture

Single activity (`MainActivity`), Navigation Compose (`ui/BocrNavHost.kt`), one
`AndroidViewModel` with `StateFlow` per screen.

```
io.bocr.android
├── BocrApplication        repository, reader prefs, ListenController (app singletons)
├── data/
│   ├── BocrRepository     the only door to BocrApi: every call on Dispatchers.IO, Result<T>,
│   │                      failures mapped to BocrError (user message); `revision` bumps on changes
│   ├── Tessdata           copies traineddata assets to filesDir/tessdata (missing/size differs)
│   ├── PageImages         BitmapFactory + inSampleSize + LruCache (no image library)
│   ├── Exporter           exportBook → cache file → SAF Uri / FileProvider share
│   └── ReaderPrefs        font, spacing, theme, margins, speech rate, voice (SharedPreferences)
├── ui/library             grid of books, New book dialog, rename/export/delete
├── ui/scan                ScanCamera (CameraX), ScanViewModel (FrameSink + event loop),
│                          ScanOverlay + OverlayMapping (quad → view math), coverage bar
├── ui/review              fix list, Fix all, page grid with long-press drag reorder, Move after…,
│                          missing tiles (Scan / Mark blank), corrections (undo overrides)
├── ui/page                zoomable page image with word boxes, editable text, shots, actions
├── ui/reader              ReaderModel (book → LazyColumn items + TTS segments), reader settings,
│                          chapters drawer, gap cards, listen bar
├── ui/settings            neural voice import (SAF archive or folder), system TTS settings
└── tts/                   TtsEngine, SystemTtsEngine, NeuralTtsEngine, ListenController,
                           PlaybackService (media3 MediaSessionService + SimpleBasePlayer)
```

The core opens lazily at the first call: `BocrApi(storageDir = noBackupFilesDir/bocr,
tessdataDir = filesDir/tessdata, fastLanguage = "eng_fast", bestLanguage = "eng")`. If it
cannot load (missing `.so`, database error) every call fails with that error and the
screens show it; nothing crashes.

### How frames and stills flow

```
CameraX (16:9 for all three use cases, so analysis quads match the preview and stills)
 ├─ Preview ─────────────── PreviewView (FILL_CENTER) + Compose Canvas overlay
 ├─ ImageAnalysis ~1280x720, YUV_420_888, KEEP_ONLY_LATEST, analyzer thread
 │     Y plane → reusable ByteArray (rowStride × height) →
 │     ScanSession.analyzeFrame(luma, w, h, rowStride, rotationDegrees, timestampMs)
 │       → FrameFeedbackFfi: regions → overlay (OverlayMapping.fillCenter), pending OCR,
 │         captureRequest = trigger id ─┐
 └─ ImageCapture max resolution,       │  one still in flight; extra requests are dropped
       CAPTURE_MODE_MINIMIZE_LATENCY ◄──┘  ("Grab now" → requestCapture() flags the core;
                                            the next analyzeFrame carries captureRequest)
       YUV_420_888 buffer when the camera binds it → submitStill(trigger, Y plane, …)
       otherwise JPEG → submitStillJpeg(trigger, jpeg, rotation)   (no shutter sound)

submitStill* failing with "slow down" (OCR backlog) shows a transient hint, not an error.
The emulator's camera cannot bind a YUV ImageCapture next to Preview + Analysis, so it
falls back to JPEG (logged as `camera.bound still_format=Jpeg`).

ScanSession.pollEvents(250) loop (while the screen is visible)
   QuickRead → "p. 142" chip · PageAccepted → tick haptic + chip · PageNeedsAttention →
   double-click haptic · CoverageChanged → coverage bar · TargetFound → banner, next target
```

Leaving the scan screen calls `finish()` (pending OCR completes in the background) and
closes the session object.

### Listening

`ListenController` holds the sentence list (`ReaderModel.segments`, each with its
`AnchorFfi`) and the position; engines only play. `SystemTtsEngine` queues a small window
of utterances ahead (`SpeechWindow`) with ids `generation:index` so callbacks from a
stopped queue are ignored, and reports `onRangeStart` for word highlighting.
`NeuralTtsEngine` (only offered when `neuralTtsAvailable()`) synthesizes up to two
sentences ahead on an IO thread (`NeuralVoice.synthesize`) and streams PCM16 mono to an
`AudioTrack` at `sampleRate()`. `PlaybackService` exposes the controller as a media3
session, so playback continues in the background with notification / lock-screen
controls. The position is saved to `setReadingPosition` while listening (throttled) and
on pause; the reader saves it on scroll (debounced) and resumes at `readingPosition`.

## Tests

* `src/test` (JVM): overlay coordinate mapping, review drop/reorder and Fix-all logic,
  speech window / utterance ids, reader model (flattening, page markers, resume),
  repository error mapping (fake `BocrApiInterface` via a dynamic proxy), export names and
  image sampling.
* `src/androidTest` (device): FFI smoke (library opens, errors surface as `BocrError`,
  create/delete book when wired), tessdata install, scan session fed blank frames (skipped
  until the core can start a session).
