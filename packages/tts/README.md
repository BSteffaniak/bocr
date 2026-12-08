# bocr_tts

Text-to-speech engine abstraction and on-device neural voices for bocr.

The Android app has two TTS engines. `SystemTtsEngine` uses Android's `TextToSpeech` and lives
entirely in Kotlin. `NeuralTtsEngine` asks this crate for PCM one sentence at a time and plays it
through `AudioTrack`. This crate provides:

| API | Purpose | Needs `neural-tts` |
| --- | --- | --- |
| `inspect_voice_dir(dir)` | Recognize a voice directory and return a `VoiceManifest` | no |
| `import_voice_archive(archive, dest_root)` | Safely extract a `.zip`/`.tar.bz2`/`.tar.gz` voice into `dest_root/<name>/` | no |
| `chunk_text(text, max_chars)` | Split text into sentence chunks (long sentences split at clauses, then words) | no |
| `to_pcm16(samples)` | f32 to i16 PCM, clipped | no |
| `load_voice(manifest, threads)` → `Box<dyn SpeechEngine>` | Load a voice; `synthesize(text, speed, speaker)` returns mono f32 samples | yes (otherwise `Err(Unsupported)`) |
| `neural_tts_available()` | Whether this build has the engine | no |

## Engine: sherpa-onnx through its C API

Synthesis uses [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). It runs Piper/VITS, Kokoro
and Matcha voices on onnxruntime and has espeak-ng built in for phonemization. The crate declares
its own `#[repr(C)]` bindings for the offline-TTS subset of `c-api.h` in `src/sherpa.rs`. A unit
test checks the struct sizes and offsets against values measured from the C header with clang. The
crate links the prebuilt shared libraries **dynamically**.

The pinned version is **v1.13.8**, the last release series that bundles espeak-ng. v2.0 removed
espeak-ng, so plain-text input to Piper and Kokoro voices would need an external phonemizer. If you
bump the version, re-check `src/sherpa.rs` against the new header.

### Why not other options

* **`sherpa-rs` / `sherpa-rs-sys` 0.6.8.** It can download Android binaries, but:
  * It generates bindings with bindgen at build time. That needs libclang, which the Nix shells do
    not expose, and the escape hatch is an env var.
  * It pins an older sherpa-onnx (v1.12.9).
  * Its TTS wrappers drop the `rule_fsts`/`rule_fars` C strings before use and never check for a
    NULL engine.
  * It always builds a cdylib and pulls in `eyre`, `hound`, `tracing` and `ureq`.
* **`ort` plus our own Piper phonemization.** We would have to reimplement or bind espeak-ng
  ourselves (GPL C code) and redo each model family's front end. That is far more work for the same
  result.

### Feature flag and build

`neural-tts` is off by default, so the rest of the workspace builds without onnxruntime. With the
feature on, `build.rs` does the following:

1. Downloads the release archive for the target from
   `github.com/k2-fsa/sherpa-onnx/releases/download/v1.13.8/` and verifies it against a pinned
   SHA-256:
   * `sherpa-onnx-v1.13.8-android.tar.bz2` for all Android ABIs
   * `…-linux-x64-shared-lib.tar.bz2` for x86_64 Linux
   * `…-linux-aarch64-shared-cpu-lib.tar.bz2` for aarch64 Linux

   The download happens at build time on the dev machine. Nothing is downloaded at runtime.
2. Caches the archive under `~/.cache/bocr/sherpa-onnx/archives/<sha256>.tar.bz2` and extracts
   `libsherpa-onnx-c-api.so` and `libonnxruntime.so` to a **stable** directory:
   `~/.cache/bocr/sherpa-onnx/v1.13.8/<rust-target>/`.
3. Copies the libraries to `OUT_DIR/sherpa-onnx/lib` and links them with `-l dylib`. Because that
   directory is inside the target dir, `cargo run` and `cargo test` add it to the loader path. The
   crate's own tests and examples also get an rpath to it.
4. On Linux hosts, also copies the toolchain's `libstdc++.so.6` and `libgcc_s.so.1` next to the
   libraries. The prebuilt library has `RPATH=$ORIGIN`, so this works on NixOS, which has no global
   library directory.
5. Exposes the directory to dependents' build scripts as `DEP_SHERPA_ONNX_C_API_LIB_DIR` (through
   `links = "sherpa-onnx-c-api"`).

Environment overrides:

* `BOCR_SHERPA_ONNX_LIB_DIR`: use this directory of libraries instead of downloading. Use it for
  other targets such as macOS.
* `BOCR_SHERPA_ONNX_CACHE`: cache root.
* `BOCR_SHERPA_ONNX_OFFLINE=1`: fail instead of downloading.

## Android packaging

Building for Android with `cargo ndk -t arm64-v8a -P 29 build -p … --features neural-tts` links
`libbocr_mobile_ffi.so` against `libsherpa-onnx-c-api.so` (a `NEEDED` entry). That library in turn
needs `libonnxruntime.so`. Both must go into the APK's `jniLibs/<abi>/`:

| ABI | Copy from (`$BOCR_SHERPA_ONNX_CACHE`, default `~/.cache/bocr/sherpa-onnx`) | Size |
| --- | --- | --- |
| `arm64-v8a` | `v1.13.8/aarch64-linux-android/libsherpa-onnx-c-api.so`, `v1.13.8/aarch64-linux-android/libonnxruntime.so` | 4.3 MB + 21.2 MB |
| `x86_64` | `v1.13.8/x86_64-linux-android/libsherpa-onnx-c-api.so`, `v1.13.8/x86_64-linux-android/libonnxruntime.so` | 4.7 MB + 24.4 MB |

You can also take the same files from
`target/<triple>/<profile>/build/bocr_tts-*/out/sherpa-onnx/lib/`, or from
`DEP_SHERPA_ONNX_C_API_LIB_DIR` in a dependent's `build.rs`.

* Both libraries link libc++ statically, so the APK does not need `libc++_shared.so`.
* espeak-ng is compiled into `libsherpa-onnx-c-api.so`. Its data files come with each voice pack
  (`espeak-ng-data/`).
* The release's `libsherpa-onnx-jni.so` and `libsherpa-onnx-cxx-api.so` are **not** needed.
* The Android loader resolves `NEEDED` entries from the app's native library directory, so Kotlin
  needs no extra `System.loadLibrary` calls.

## Voice layouts

These are the layouts of sherpa-onnx's published voice archives, from the `tts-models` release on
GitHub. Every layout needs `tokens.txt`. A directory that only wraps one subdirectory is looked
through.

| Kind | Detected by | Files used |
| --- | --- | --- |
| `kokoro` | `voices.bin` | model `.onnx` (`model.onnx` preferred, fp32 over `.int8.`), `voices.bin` (speaker count = size / 522240), optional `espeak-ng-data/`, `lexicon-us-en.txt` > `lexicon-gb-en.txt` > `lexicon.txt` > first `lexicon*.txt`; 24 kHz |
| `matcha` | an `.onnx` named `*vocos*`/`*hifigan*`/`*vocoder*` | acoustic model `.onnx`, vocoder, `espeak-ng-data/` or `lexicon.txt` |
| `vits` (Piper and others) | otherwise | one model `.onnx`, `espeak-ng-data/` and/or `lexicon.txt`; `<model>.onnx.json` (Piper) gives `num_speakers` and `sample_rate` |

Matcha archives (`matcha-icefall-*`) do not include a vocoder. You have to add one, for example
`vocos-22khz-univ.onnx` from the `vocoder-models` release. A `matcha*` directory without a vocoder
is rejected with a message saying so. Any `*.fst` or `*.far` text-normalization rules in the voice
directory are passed to sherpa-onnx.

`import_voice_archive` detects the format from magic bytes, so a file copied from a SAF URI
without an extension still imports. Extraction is all-or-nothing through a staging directory and
rejects:

* absolute paths, `..` and backslashes
* symlinks, hard links and special files
* more than 2 GiB or 100 000 entries

The voice name is the archive's single top-level directory, or else the file stem. An existing
`dest_root/<name>` gives `AlreadyExists`.

## Testing

```sh
cargo test -p bocr_tts                       # layouts, import safety, chunking, PCM
# Real synthesis, after downloading e.g. vits-piper-en_US-amy-low.tar.bz2 from
# https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models and extracting it:
BOCR_TEST_VOICE_DIR=…/vits-piper-en_US-amy-low \
BOCR_TEST_VOICE_ARCHIVE=…/vits-piper-en_US-amy-low.tar.bz2 \
  cargo test -p bocr_tts --features neural-tts -- --include-ignored
cargo run -p bocr_tts --features neural-tts --example say -- <voice-dir> out.wav "Hello."
```

## Limitations

* sherpa-onnx's C API cannot propagate C++ exceptions. A corrupt `.onnx` that passes validation
  can abort the process when it loads. `load_voice` checks that the required files exist and are
  not empty first. Load voices the user just imported once, in a disposable context, if that
  matters.
* `SherpaOnnxOfflineTtsGenerate` returns the whole utterance, with no streaming callback. Keep
  chunks to about one sentence (`chunk_text`) for low latency.
* The pinned binaries cover Linux x86_64/aarch64 and Android (all four ABIs). Other targets need
  `BOCR_SHERPA_ONNX_LIB_DIR`.
