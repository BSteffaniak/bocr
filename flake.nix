{
  description = "bocr development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      rust-overlay,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ (import rust-overlay) ];
          config = {
            # The Android SDK and its components; nixpkgs names them after their
            # archive files, so match androidenv's shared meta.
            allowUnfreePredicate = pkg: (pkg.meta.homepage or null) == "https://developer.android.com/tools";
            android_sdk.accept_license = true;
          };
        };
        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          extensions = [
            "rustfmt"
            "clippy"
            "rust-src"
          ];
          targets = [
            "aarch64-linux-android"
            "x86_64-linux-android"
          ];
        };
        # Versions must match apps/android/app/build.gradle.kts (compileSdk,
        # buildToolsVersion, ndkVersion): the Nix SDK is read-only.
        androidAbi = if pkgs.stdenv.hostPlatform.isAarch64 then "arm64-v8a" else "x86_64";
        androidBuildToolsVersion = "36.0.0";
        androidNdkVersion = "29.0.14206865";
        androidSdk =
          (pkgs.androidenv.composeAndroidPackages {
            platformVersions = [ "36" ];
            buildToolsVersions = [ androidBuildToolsVersion ];
            includeNDK = true;
            ndkVersions = [ androidNdkVersion ];
            # cmake for the Tesseract/Leptonica NDK build.
            cmakeVersions = [ "3.31.6" ];
            includeEmulator = true;
            includeSystemImages = true;
            systemImageTypes = [ "google_apis" ];
            abiVersions = [ androidAbi ];
            includeSources = false;
          }).androidsdk;
        androidSdkRoot = "${androidSdk}/libexec/android-sdk";
        androidShell = {
          extraInputs = [
            androidSdk
            pkgs.cargo-ndk
            pkgs.qrencode
          ];
          extraShellHook = ''
            export ANDROID_HOME="${androidSdkRoot}"
            export ANDROID_SDK_ROOT="${androidSdkRoot}"
            export ANDROID_NDK_HOME="${androidSdkRoot}/ndk-bundle"
            export ANDROID_NDK_ROOT="${androidSdkRoot}/ndk-bundle"
            export NDK_HOME="${androidSdkRoot}/ndk-bundle"
            export PATH="${androidSdkRoot}/platform-tools:${androidSdkRoot}/emulator:$PATH"
            # Gradle's Maven aapt2 is dynamically linked and cannot run on NixOS.
            export GRADLE_OPTS="''${GRADLE_OPTS:+$GRADLE_OPTS }-Dorg.gradle.project.android.aapt2FromMavenOverride=${androidSdkRoot}/build-tools/${androidBuildToolsVersion}/aapt2"
            export BOCR_ANDROID_ABI="${androidAbi}"
            # cargo-ndk points cc-rs at the NDK clang; host build scripts
            # (e.g. ring under the Tesseract downloader) need the host compiler.
            host_triple="$(rustc -vV | sed -n 's/^host: //p' | tr - _)"
            export "CC_''${host_triple}=cc" "CXX_''${host_triple}=c++"
            if [ -z "''${BOCR_SHELL_QUIET:-}" ]; then
              echo "Android SDK: $ANDROID_HOME (emulator ABI $BOCR_ANDROID_ABI)"
            fi
          '';
        };
        mkBocrShell =
          {
            extraInputs ? [ ],
            extraShellHook ? "",
          }:
          pkgs.mkShell {
            buildInputs =
              with pkgs;
              [
                rustToolchain
                cargo-deny
                cargo-nextest
                cargo-machete
                rust-analyzer
                taplo
                pkg-config
                cmake
                clang
                openssl
                jdk21_headless
                python3
              ]
              ++ extraInputs;

            shellHook = ''
              for override in RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER; do
                if [ -n "''${!override:-}" ]; then
                  echo "bocr: $override conflicts with the Nix-owned compiler; unset it before entering." >&2
                  exit 1
                fi
              done
              export PATH="${rustToolchain}/bin:$PATH"
              cargo_home_bin="''${CARGO_HOME:-$HOME/.cargo}/bin"
              case ":$PATH:" in
                *":$cargo_home_bin:"*) ;;
                *) export PATH="$PATH:$cargo_home_bin" ;;
              esac
              export RUSTC="${rustToolchain}/bin/rustc"
              export RUSTDOC="${rustToolchain}/bin/rustdoc"
              checkout="$(git rev-parse --show-toplevel 2>/dev/null || pwd -P)"
              export CARGO_TARGET_DIR="$checkout/target/nix/${builtins.baseNameOf rustToolchain}"
              export CARGO_PROFILE_DEV_SPLIT_DEBUGINFO="''${CARGO_PROFILE_DEV_SPLIT_DEBUGINFO:-unpacked}"
              ${extraShellHook}
            '';
          };
      in
      {
        packages.rust-toolchain = rustToolchain;
        devShells.default = mkBocrShell { };
        devShells.android = mkBocrShell androidShell;
      }
    );
}
