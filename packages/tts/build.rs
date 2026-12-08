//! Provides prebuilt sherpa-onnx (C API) + onnxruntime shared libraries for the
//! `neural-tts` feature.
//!
//! The libraries come from the pinned sherpa-onnx GitHub release archives
//! (checked with SHA-256), are cached outside the target directory, and are
//! copied into `OUT_DIR/lib` for linking. Without `neural-tts` this script does
//! nothing.
//!
//! Environment:
//! * `BOCR_SHERPA_ONNX_LIB_DIR`: use this directory (containing
//!   `libsherpa-onnx-c-api` and `libonnxruntime`) instead of downloading.
//! * `BOCR_SHERPA_ONNX_CACHE`: cache directory (default
//!   `$XDG_CACHE_HOME/bocr/sherpa-onnx` or `~/.cache/bocr/sherpa-onnx`).
//! * `BOCR_SHERPA_ONNX_OFFLINE`: fail instead of downloading.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "neural-tts")]
    sherpa::provide();
}

#[cfg(feature = "neural-tts")]
mod sherpa {
    use std::env;
    use std::fs;
    use std::io::Read as _;
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::Duration;

    use sha2::{Digest as _, Sha256};

    /// Pinned sherpa-onnx release. v1.13.x is the last series that bundles
    /// espeak-ng (v2.0 dropped it, so Piper/Kokoro voices would need external
    /// phonemization).
    const VERSION: &str = "v1.13.8";

    /// Shared libraries to link and ship, in load order.
    const LIBS: [&str; 2] = ["onnxruntime", "sherpa-onnx-c-api"];

    struct Dist {
        archive: &'static str,
        sha256: &'static str,
        /// Directory inside the archive holding the shared libraries.
        lib_subdir: &'static str,
    }

    const ANDROID_ARCHIVE: &str = "sherpa-onnx-v1.13.8-android.tar.bz2";
    const ANDROID_SHA256: &str = "2ff63469a71cb6009aa2e3ed5f4a670f8abdcbe4bb9ffd23776afc792a6b4f44";

    fn dist_for(target: &str) -> Option<Dist> {
        let android = |abi: &'static str| Dist {
            archive: ANDROID_ARCHIVE,
            sha256: ANDROID_SHA256,
            lib_subdir: abi,
        };
        Some(match target {
            "aarch64-linux-android" => android("jniLibs/arm64-v8a"),
            "x86_64-linux-android" => android("jniLibs/x86_64"),
            "armv7-linux-androideabi" => android("jniLibs/armeabi-v7a"),
            "i686-linux-android" => android("jniLibs/x86"),
            "x86_64-unknown-linux-gnu" => Dist {
                archive: "sherpa-onnx-v1.13.8-linux-x64-shared-lib.tar.bz2",
                sha256: "3892d184be41027e18165e67f549cd4e4cdd8dcd73ac5579e97afd55e14e30b6",
                lib_subdir: "lib",
            },
            "aarch64-unknown-linux-gnu" => Dist {
                archive: "sherpa-onnx-v1.13.8-linux-aarch64-shared-cpu-lib.tar.bz2",
                sha256: "fb98b80628a383909bf83626daca2e0d0ffc93bf1f7d222eaaa4282b388f072f",
                lib_subdir: "lib",
            },
            _ => return None,
        })
    }

    pub fn provide() {
        for var in [
            "BOCR_SHERPA_ONNX_LIB_DIR",
            "BOCR_SHERPA_ONNX_CACHE",
            "BOCR_SHERPA_ONNX_OFFLINE",
            "CC",
        ] {
            println!("cargo:rerun-if-env-changed={var}");
        }
        let target = env::var("TARGET").expect("TARGET must be set");
        let target_os = env::var("CARGO_CFG_TARGET_OS").expect("CARGO_CFG_TARGET_OS must be set");
        let dylib_ext = if target_os == "macos" { "dylib" } else { "so" };

        let source_dir = if let Some(dir) = env::var_os("BOCR_SHERPA_ONNX_LIB_DIR") {
            PathBuf::from(dir)
        } else {
            let dist = dist_for(&target).unwrap_or_else(|| {
                panic!(
                    "bocr_tts: no pinned sherpa-onnx {VERSION} binaries for target {target}; \
                     set BOCR_SHERPA_ONNX_LIB_DIR to a directory with libsherpa-onnx-c-api and \
                     libonnxruntime"
                )
            });
            extracted_libs(&dist, &target, dylib_ext)
        };

        // Copy into OUT_DIR so the link search path lies inside the target
        // directory: `cargo run`/`cargo test` then put it on the loader path
        // for every dependent binary.
        let out_lib = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"))
            .join("sherpa-onnx")
            .join("lib");
        fs::create_dir_all(&out_lib).unwrap_or_else(|error| {
            panic!("failed to create {}: {error}", out_lib.display());
        });
        for lib in LIBS {
            let name = format!("lib{lib}.{dylib_ext}");
            let src = source_dir.join(&name);
            assert!(
                src.is_file(),
                "bocr_tts: {} is missing (from {})",
                name,
                source_dir.display()
            );
            copy_if_changed(&src, &out_lib.join(&name));
        }

        println!("cargo:rustc-link-search=native={}", out_lib.display());
        for lib in LIBS {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        if target_os == "linux" {
            // The prebuilt desktop library needs the toolchain's C++ runtime
            // and has RPATH=$ORIGIN; place the runtime next to it so it loads
            // even where there is no global library directory (NixOS).
            for runtime in ["libstdc++.so.6", "libgcc_s.so.1"] {
                if let Some(path) = toolchain_file(&target, runtime) {
                    copy_if_changed(&path, &out_lib.join(runtime));
                }
            }
            // Own tests and examples find the libraries without
            // LD_LIBRARY_PATH.
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_lib.display());
        }
        // Read by dependents as DEP_SHERPA_ONNX_C_API_LIB_DIR.
        println!("cargo:lib_dir={}", out_lib.display());
        println!("cargo:version={VERSION}");
    }

    /// Asks the target C compiler where a runtime library lives.
    fn toolchain_file(target: &str, name: &str) -> Option<PathBuf> {
        let compiler = env::var_os(format!("CC_{}", target.replace('-', "_")))
            .or_else(|| env::var_os(format!("CC_{target}")))
            .or_else(|| env::var_os("TARGET_CC"))
            .or_else(|| env::var_os("CC"))
            .unwrap_or_else(|| "cc".into());
        let output = std::process::Command::new(compiler)
            .arg(format!("-print-file-name={name}"))
            .output()
            .ok()?;
        let path = PathBuf::from(String::from_utf8(output.stdout).ok()?.trim());
        (output.status.success() && path.is_absolute() && path.is_file()).then_some(path)
    }

    fn copy_if_changed(src: &Path, dst: &Path) {
        let same = match (fs::metadata(src), fs::metadata(dst)) {
            (Ok(a), Ok(b)) => a.len() == b.len() && fs::read(src).ok() == fs::read(dst).ok(),
            _ => false,
        };
        if !same {
            // Sources may be read-only (Nix store), and so may an old copy.
            let _ = fs::remove_file(dst);
            fs::copy(src, dst).unwrap_or_else(|error| {
                panic!(
                    "failed to copy {} -> {}: {error}",
                    src.display(),
                    dst.display()
                )
            });
        }
    }

    fn cache_root() -> PathBuf {
        if let Some(dir) = env::var_os("BOCR_SHERPA_ONNX_CACHE") {
            return PathBuf::from(dir);
        }
        if let Some(dir) = env::var_os("XDG_CACHE_HOME").filter(|dir| !dir.is_empty()) {
            return PathBuf::from(dir).join("bocr").join("sherpa-onnx");
        }
        if let Some(home) = env::var_os("HOME").filter(|dir| !dir.is_empty()) {
            return PathBuf::from(home)
                .join(".cache")
                .join("bocr")
                .join("sherpa-onnx");
        }
        PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set")).join("cache")
    }

    /// Returns `<cache>/<VERSION>/<target>/`, extracting the libraries there
    /// once. The path is stable so packaging (Gradle) can copy from it.
    fn extracted_libs(dist: &Dist, target: &str, dylib_ext: &str) -> PathBuf {
        let root = cache_root();
        let dir = root.join(VERSION).join(target);
        let stamp = dir.join(".sha256");
        let complete = fs::read_to_string(&stamp).is_ok_and(|s| s.trim() == dist.sha256)
            && LIBS
                .iter()
                .all(|lib| dir.join(format!("lib{lib}.{dylib_ext}")).is_file());
        if complete {
            return dir;
        }

        let archive = download_verified(dist, &root.join("archives"));
        let staging = dir.with_extension(format!("tmp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&staging);
        fs::create_dir_all(&staging).unwrap_or_else(|error| {
            panic!("failed to create {}: {error}", staging.display());
        });
        let wanted: Vec<String> = LIBS
            .iter()
            .map(|lib| format!("{}/lib{lib}.{dylib_ext}", dist.lib_subdir))
            .collect();
        let decoder = bzip2::read::BzDecoder::new(archive.as_slice());
        let mut tar = tar::Archive::new(decoder);
        let entries = tar
            .entries()
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", dist.archive));
        for entry in entries {
            let mut entry =
                entry.unwrap_or_else(|error| panic!("failed to read {}: {error}", dist.archive));
            let path = entry
                .path()
                .unwrap_or_else(|error| panic!("bad path in {}: {error}", dist.archive))
                .to_string_lossy()
                .into_owned();
            let Some(wanted_path) = wanted.iter().find(|w| path.ends_with(w.as_str())) else {
                continue;
            };
            let name = Path::new(wanted_path)
                .file_name()
                .expect("library path has a file name");
            let mut bytes = Vec::new();
            entry
                .read_to_end(&mut bytes)
                .unwrap_or_else(|error| panic!("failed to extract {path}: {error}"));
            fs::write(staging.join(name), bytes).unwrap_or_else(|error| {
                panic!("failed to write {}: {error}", staging.display());
            });
        }
        for lib in LIBS {
            let name = format!("lib{lib}.{dylib_ext}");
            assert!(
                staging.join(&name).is_file(),
                "bocr_tts: {} does not contain {}/{name}",
                dist.archive,
                dist.lib_subdir
            );
        }
        fs::write(staging.join(".sha256"), dist.sha256).unwrap_or_else(|error| {
            panic!("failed to write stamp in {}: {error}", staging.display());
        });
        let _ = fs::remove_dir_all(&dir);
        if let Some(parent) = dir.parent() {
            fs::create_dir_all(parent).unwrap_or_else(|error| {
                panic!("failed to create {}: {error}", parent.display());
            });
        }
        if fs::rename(&staging, &dir).is_err() {
            // Another build installed it concurrently.
            let _ = fs::remove_dir_all(&staging);
        }
        dir
    }

    fn download_verified(dist: &Dist, archive_dir: &Path) -> Vec<u8> {
        let cache_path = archive_dir.join(format!("{}.tar.bz2", dist.sha256));
        if let Ok(bytes) = fs::read(&cache_path) {
            if sha256_hex(&bytes) == dist.sha256 {
                return bytes;
            }
            println!(
                "cargo:warning=bocr_tts: cached {} has a bad sha256; redownloading",
                cache_path.display()
            );
        }
        let url = format!(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/{VERSION}/{}",
            dist.archive
        );
        assert!(
            env::var_os("BOCR_SHERPA_ONNX_OFFLINE").is_none(),
            "bocr_tts: {url} is not cached at {} and BOCR_SHERPA_ONNX_OFFLINE is set",
            cache_path.display()
        );

        let client = reqwest::blocking::Client::builder()
            .user_agent("bocr-tts-build/0.0.1")
            .connect_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(900))
            .build()
            .expect("failed to build HTTP client");
        let mut errors = Vec::new();
        for attempt in 1..=4_u64 {
            match download_attempt(&client, &url, dist.sha256) {
                Ok(bytes) => {
                    write_atomic(&cache_path, &bytes);
                    return bytes;
                }
                Err(error) => {
                    errors.push(format!("attempt {attempt}: {error}"));
                    thread::sleep(Duration::from_secs(attempt * 2));
                }
            }
        }
        panic!(
            "bocr_tts: failed to download {url} (expected sha256 {})\n{}",
            dist.sha256,
            errors.join("\n")
        );
    }

    fn download_attempt(
        client: &reqwest::blocking::Client,
        url: &str,
        expected_sha256: &str,
    ) -> Result<Vec<u8>, String> {
        let bytes = client
            .get(url)
            .send()
            .and_then(reqwest::blocking::Response::error_for_status)
            .map_err(|error| format!("request failed: {error}"))?
            .bytes()
            .map_err(|error| format!("failed to read body: {error}"))?
            .to_vec();
        let actual = sha256_hex(&bytes);
        if actual == expected_sha256 {
            Ok(bytes)
        } else {
            Err(format!(
                "sha256 mismatch: expected {expected_sha256}, got {actual}"
            ))
        }
    }

    fn write_atomic(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap_or_else(|error| {
                panic!("failed to create {}: {error}", parent.display());
            });
        }
        let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
        fs::write(&tmp, bytes).unwrap_or_else(|error| {
            panic!("failed to write {}: {error}", tmp.display());
        });
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        use std::fmt::Write as _;
        Sha256::digest(bytes)
            .iter()
            .fold(String::with_capacity(64), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            })
    }
}
