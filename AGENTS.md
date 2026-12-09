# bocr agent guide

bocr turns photographed book pages into a digital book (read or listen). Kotlin/Compose Android
app (`apps/android`) over a Rust core exposed with UniFFI (`packages/mobile-ffi`). See
`docs/PLAN.md` for the product and architecture.

## Toolchain

* Use the Nix toolchain only: `nix develop` (host) or `nix develop .#android` (SDK, NDK,
  cargo-ndk). Non-interactive: `nix develop .#android --command <cmd>`; set `BOCR_SHELL_QUIET=1`.
* Tesseract/Leptonica come from bcode's `bcode_tesseract_ocr` (static, downloaded and built by its
  build script; first build takes a few minutes).
* Android cross builds: `cargo ndk -t arm64-v8a -P 29 build -p <crate>`.

## Workspace conventions

* Crates live in `packages/<name>/` named `bocr_<name>`; shared data types live in the sibling
  `packages/<name>/models` crate (`bocr_<name>_models`, types only, no logic).
* No generic `core`/`common`/`utils` crates.
* Every dependency is declared once in the root `[workspace.dependencies]`
  (`default-features = false`) and used as `{ workspace = true }`.
* Every crate has `default = []` and `fail-on-warnings` features, and starts with:

  ```rust
  #![cfg_attr(feature = "fail-on-warnings", deny(warnings))]
  #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
  #![allow(clippy::multiple_crate_versions)]
  ```

* Fix clippy findings at the root cause. Item-level `#[allow]` only with a comment saying why.
  No wildcard imports outside `#[cfg(test)]` modules.
* Public items are documented; fallible functions have an `# Errors` section with `*` bullets.
* `#[must_use]` on constructors and getters that return neither `Result` nor `Option`.
* Prefer `BTreeMap`/`BTreeSet` (deterministic iteration) over hash maps.
* Errors: `thiserror` enums per crate. Logging: `log` macros with dot-namespaced messages
  (`log::debug!("capture.trigger region={side:?}")`).
* Persistence goes through `switchy_database` typed query builders; no raw SQL.

## Invariants

* Observations (one page captured once) are immutable facts. Page identity, order, gaps and
  book text are derived from observations plus user overrides and can always be recomputed.
* User overrides are hard constraints. Conflicts are reported, never silently resolved.
* Acknowledged writes are durable; unknown or corrupt state is an error, never treated as empty.
* Interactive paths (frame analysis) are bounded; background work has explicit backpressure.
* The app is fully offline: no network access at runtime. The one exception is debug builds
  paired by `scripts/android.sh share`, which send scan diagnostics to the developer's machine
  (`data/Feedback.kt`, `src/debug/AndroidManifest.xml`); release builds have no network
  permission.

## Validation

For every change, run for the crates you touched:

```sh
cargo fmt
cargo clippy -p <crate> --all-targets -- -D warnings
cargo test -p <crate>
```

Android changes: `scripts/android.sh install` and `scripts/android.sh test` on the emulator.
Report each command with PASS/FAIL.
