#!/usr/bin/env bash
# Build, run and see the bocr Android app (apps/android) on a local emulator.
# Runs inside `nix develop .#android`, re-entering it when needed.
#
#   scripts/android.sh start [--window] [--cold]  boot the bocr-dev emulator (headless)
#   scripts/android.sh stop | status
#   scripts/android.sh install                    build the debug app and install it
#   scripts/android.sh launch [ROUTE]             (re)start the app, wait for it; ROUTE
#                                                 opens a screen (debug app): scan/1,
#                                                 review/1, reader/1, page/1/2, settings
#   scripts/android.sh screenshot [FILE.png]      save the screen, print its path
#   scripts/android.sh ui                         list visible elements and their centers
#   scripts/android.sh tap --text T | --id ID | X Y
#   scripts/android.sh type TEXT | key KEYCODE    e.g. key BACK, key ENTER
#   scripts/android.sh wait --text T [--timeout SECONDS] [--gone]
#   scripts/android.sh logcat [--all] [--clear]   app's log lines and crashes (all with --all)
#   scripts/android.sh test [GRADLE_ARGS...]      instrumented tests on the emulator
#   scripts/android.sh unit-test [GRADLE_ARGS...] JVM unit tests (no device)
#   scripts/android.sh gradle ARGS...             ./gradlew in apps/android, with the ABI
#   scripts/android.sh share [--release] [ABI] | share stop
#                                                 build a phone APK (default arm64-v8a,
#                                                 optimized core), serve it on this
#                                                 machine's LAN and print a QR code;
#                                                 --release signs it with the keystore
#   scripts/android.sh feedback [start | stop | status | inbox]
#                                                 the LAN receiver for scan diagnostics
#                                                 from the debug app (`share` starts it
#                                                 and pairs the APK it serves); uploads
#                                                 land in target/feedback/inbox
#   scripts/android.sh phone pair IP:PORT CODE | phone connect IP:PORT | phone disconnect
#                                                 your phone over wireless debugging;
#                                                 then ANDROID_DEVICE=phone before any
#                                                 command drives it instead of the emulator
#   scripts/android.sh keystore                   make the local release signing key
#                                                 (once; prints where it lives)
#   scripts/android.sh release-apk [--version V] [--version-code N] [--abi ABI] DIR
#                                                 a signed release APK (optimized core)
#                                                 in DIR, its signature checked; the key
#                                                 from BOCR_ANDROID_KEYSTORE* or `keystore`
#
# The emulator's virtual device lives in target/android/avd, apart from ~/.android
# and Android Studio's. ANDROID_EMULATOR_PORT picks the console port (default 5590),
# so the device serial is emulator-<port>. Its back camera is the virtual 3D scene.
# BOCR_CARGO_TARGET_DIR overrides the dev shell's CARGO_TARGET_DIR (e.g. a separate
# target directory per agent, to avoid cargo lock contention).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Only the android dev shell sets BOCR_ANDROID_ABI; re-enter through it otherwise.
if [[ -z "${BOCR_ANDROID_ABI:-}" ]]; then
  BOCR_SHELL_QUIET=1 exec nix develop --option warn-dirty false "$ROOT_DIR#android" \
    --command "$0" "$@"
fi

if [[ -n "${BOCR_CARGO_TARGET_DIR:-}" ]]; then
  export CARGO_TARGET_DIR="$BOCR_CARGO_TARGET_DIR"
fi
APP_DIR="$ROOT_DIR/apps/android"
STATE_DIR="$ROOT_DIR/target/android"
export ANDROID_AVD_HOME="$STATE_DIR/avd"
AVD_NAME="bocr-dev"
API_LEVEL="36"
SYSTEM_IMAGE="system-images;android-$API_LEVEL;google_apis;$BOCR_ANDROID_ABI"
PORT="${ANDROID_EMULATOR_PORT:-5590}"
export ANDROID_SERIAL="emulator-$PORT"
# ANDROID_DEVICE=phone points every command at the phone `phone connect` reached.
PHONE_FILE="$STATE_DIR/phone"
GRADLE_EXTRA=()
if [[ "${ANDROID_DEVICE:-emulator}" == phone ]]; then
  [[ -s "$PHONE_FILE" ]] || { echo "error: no phone; run '$0 phone connect ADDRESS' first" >&2; exit 1; }
  ANDROID_SERIAL="$(cat "$PHONE_FILE")"
  BOCR_ANDROID_ABI="$(adb -s "$ANDROID_SERIAL" shell getprop ro.product.cpu.abi 2>/dev/null | tr -d '\r')"
  [[ -n "$BOCR_ANDROID_ABI" ]] || { echo "error: phone $ANDROID_SERIAL is not reachable; run '$0 phone connect' again" >&2; exit 1; }
  # A debug core is several times larger and slower; phones get the optimized one.
  GRADLE_EXTRA=(-Pbocr.android.cargoRelease=true)
fi
# The debug app (what `install` builds); the signed release app is io.bocr.android.
PACKAGE="io.bocr.android.debug"
ACTIVITY="$PACKAGE/io.bocr.android.MainActivity"

usage() {
  sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

die() {
  echo "error: $*" >&2
  exit 1
}

# Your own phone over wireless debugging (Developer options > Wireless debugging, same
# Wi-Fi): `pair` once with the code it shows, then `connect` to the address it shows.
phone() {
  case "${1:-}" in
    pair)
      [[ $# -eq 3 ]] || die "usage: $0 phone pair IP:PAIRING_PORT CODE"
      adb pair "$2" "$3"
      ;;
    connect)
      [[ $# -eq 2 ]] || die "usage: $0 phone connect IP:PORT"
      local out
      out="$(adb connect "$2" 2>&1)"
      echo "$out"
      [[ "$out" == *"connected to"* ]] || die "could not connect to $2"
      mkdir -p "$STATE_DIR"
      echo "$2" >"$PHONE_FILE"
      echo "ANDROID_DEVICE=phone $0 <command> now drives $(adb -s "$2" shell getprop ro.product.model | tr -d '\r')"
      ;;
    disconnect)
      [[ -s "$PHONE_FILE" ]] && adb disconnect "$(cat "$PHONE_FILE")" || true
      rm -f "$PHONE_FILE"
      ;;
    *) die "usage: $0 phone pair IP:PORT CODE | connect IP:PORT | disconnect" ;;
  esac
}

booted() {
  [[ "$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" == "1" ]]
}

require_device() {
  booted || die "emulator $ANDROID_SERIAL is not running; run '$0 start' first"
}

gradle() {
  (cd "$APP_DIR" && ./gradlew --console=plain "-Pbocr.android.abis=$BOCR_ANDROID_ABI" ${GRADLE_EXTRA[@]+"${GRADLE_EXTRA[@]}"} "$@")
}

start() {
  local window=0 cold=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --window) window=1; shift ;;
      --cold) cold=1; shift ;;
      *) usage ;;
    esac
  done
  if booted; then
    echo "emulator $ANDROID_SERIAL already running"
    return
  fi
  mkdir -p "$ANDROID_AVD_HOME"
  if [[ ! -d "$ANDROID_AVD_HOME/$AVD_NAME.avd" ]]; then
    # avdmanager warns about the Nix SDK's layout (NDK location, devices.xml) every
    # time; show its output only when creation fails.
    local created
    if ! created="$(echo no | avdmanager create avd --name "$AVD_NAME" --package "$SYSTEM_IMAGE" \
      --device pixel_6 2>&1)"; then
      echo "$created" >&2
      die "could not create the $AVD_NAME virtual device"
    fi
    # Keyboard input from adb, room for app installs, and a back camera that shows
    # the emulator's virtual 3D scene (enough to exercise the scan screen).
    {
      echo "hw.keyboard=yes"
      echo "disk.dataPartition.size=6G"
      echo "hw.camera.back=virtualscene"
      echo "hw.camera.front=none"
    } >>"$ANDROID_AVD_HOME/$AVD_NAME.avd/config.ini"
  fi
  local args=(-avd "$AVD_NAME" -port "$PORT" -no-audio -no-boot-anim)
  if [[ "$window" == 0 ]]; then
    args+=(-no-window -gpu swiftshader_indirect)
  fi
  if [[ "$cold" == 1 ]]; then
    args+=(-no-snapshot-load)
  fi
  [[ -r /dev/kvm && -w /dev/kvm ]] || echo "warning: /dev/kvm is not usable; the emulator will be very slow" >&2
  nohup emulator "${args[@]}" >"$STATE_DIR/emulator.log" 2>&1 &
  echo $! >"$STATE_DIR/emulator.pid"
  echo "starting $ANDROID_SERIAL (log: $STATE_DIR/emulator.log)"
  local deadline=$((SECONDS + 300))
  adb start-server >/dev/null 2>&1
  until booted; do
    if ! kill -0 "$(cat "$STATE_DIR/emulator.pid")" 2>/dev/null; then
      tail -20 "$STATE_DIR/emulator.log" >&2
      die "emulator exited during boot"
    fi
    ((SECONDS < deadline)) || die "emulator did not finish booting within 300s"
    sleep 2
  done
  # Settle the device for driving and tests: awake, unlocked, no animations.
  adb shell input keyevent KEYCODE_WAKEUP
  adb shell wm dismiss-keyguard >/dev/null 2>&1 || true
  adb shell svc power stayon true
  for scale in window_animation_scale transition_animation_scale animator_duration_scale; do
    adb shell settings put global "$scale" 0
  done
  echo "emulator $ANDROID_SERIAL booted"
}

stop() {
  if adb devices | grep -q "^$ANDROID_SERIAL"; then
    adb emu kill >/dev/null 2>&1 || true
  fi
  local pid_file="$STATE_DIR/emulator.pid"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file")"
    for _ in $(seq 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    kill "$pid" 2>/dev/null || true
    rm -f "$pid_file"
  fi
  echo "emulator $ANDROID_SERIAL stopped"
}

status() {
  if booted; then
    echo "emulator $ANDROID_SERIAL: booted (Android $(adb shell getprop ro.build.version.release | tr -d '\r'), $BOCR_ANDROID_ABI)"
    if adb shell pm path "$PACKAGE" >/dev/null 2>&1; then
      echo "app $PACKAGE: installed"
    else
      echo "app $PACKAGE: not installed"
    fi
  else
    echo "emulator $ANDROID_SERIAL: not running"
    return 1
  fi
}

install() {
  require_device
  gradle generateUniffiKotlinBindings :app:installDebug
}

launch() {
  require_device
  adb shell am force-stop "$PACKAGE"
  local extra=()
  [[ $# -ge 1 ]] && extra=(--es route "$1")
  adb shell am start -W -n "$ACTIVITY" ${extra[@]+"${extra[@]}"} | grep -E "Status|TotalTime|Error" || true
}

screenshot() {
  require_device
  local file="${1:-$STATE_DIR/screens/$(date +%Y%m%d-%H%M%S).png}"
  mkdir -p "$(dirname "$file")"
  adb exec-out screencap -p >"$file"
  echo "$file"
}

# Dump the UI tree to a local XML file and print its path.
dump_ui() {
  local file="$STATE_DIR/ui.xml"
  mkdir -p "$STATE_DIR"
  adb shell uiautomator dump /sdcard/bocr-ui.xml >/dev/null
  adb exec-out cat /sdcard/bocr-ui.xml >"$file"
  echo "$file"
}

# ui_query FILE MODE [ARG]: MODE list prints every meaningful node; MODE text prints
# "X Y" for the first node whose text or content description is ARG (else the first
# that contains it); MODE id for the first whose resource id is or ends with ARG.
ui_query() {
  python3 -I - "$@" <<'PY'
import re
import sys
import xml.etree.ElementTree as ET

path, mode = sys.argv[1], sys.argv[2]
needle = sys.argv[3] if len(sys.argv) > 3 else ""
root = ET.parse(path).getroot()
exact, partial = [], []


def center(node):
    nums = [int(n) for n in re.findall(r"-?\d+", node.get("bounds", ""))]
    if len(nums) != 4:
        return None
    x1, y1, x2, y2 = nums
    return (x1 + x2) // 2, (y1 + y2) // 2


for node in root.iter("node"):
    text = node.get("text", "")
    desc = node.get("content-desc", "")
    rid = node.get("resource-id", "")
    point = center(node)
    if point is None:
        continue
    if mode == "list":
        flags = [
            name
            for name in ("clickable", "focused", "checked", "selected", "password")
            if node.get(name) == "true"
        ]
        if node.get("enabled") == "false":
            flags.append("disabled")
        if not (text or desc or rid or "clickable" in flags):
            continue
        cls = node.get("class", "").rsplit(".", 1)[-1]
        parts = [f"({point[0]},{point[1]})", cls]
        if text:
            parts.append(repr(text))
        if desc:
            parts.append(f"desc={desc!r}")
        if rid:
            parts.append(f"id={rid.split('/', 1)[-1]}")
        if flags:
            parts.append(" ".join(flags))
        print("  ".join(parts))
    elif mode == "text":
        # An exact label wins over one that merely contains the text.
        if needle in (text, desc):
            exact.append(point)
        elif needle in text or needle in desc:
            partial.append(point)
    elif mode == "id" and rid and (rid == needle or rid.endswith("/" + needle)):
        exact.append(point)

matches = exact or partial
if matches:
    print(*matches[0])
PY
}

ui() {
  require_device
  ui_query "$(dump_ui)" list
}

tap() {
  require_device
  local x y point
  case "${1:-}" in
    --text | --id)
      [[ $# -eq 2 ]] || usage
      point="$(ui_query "$(dump_ui)" "${1#--}" "$2")"
      [[ -n "$point" ]] || die "no element matching $1 '$2' (see '$0 ui')"
      read -r x y <<<"$point"
      ;;
    *)
      [[ $# -eq 2 ]] || usage
      x="$1"
      y="$2"
      ;;
  esac
  adb shell input tap "$x" "$y"
  echo "tapped ($x,$y)"
}

type_text() {
  require_device
  [[ $# -ge 1 ]] || usage
  # `input text` takes %s for a space and needs shell metacharacters escaped.
  local text="$*"
  text="${text// /%s}"
  text="$(printf '%q' "$text")"
  adb shell input text "$text"
}

key() {
  require_device
  [[ $# -eq 1 ]] || usage
  local code="$1"
  [[ "$code" == KEYCODE_* || "$code" =~ ^[0-9]+$ ]] || code="KEYCODE_$code"
  adb shell input keyevent "$code"
}

wait_for() {
  require_device
  local text="" timeout=30 gone=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --text) text="$2"; shift 2 ;;
      --timeout) timeout="$2"; shift 2 ;;
      --gone) gone=1; shift ;;
      *) usage ;;
    esac
  done
  [[ -n "$text" ]] || usage
  local deadline=$((SECONDS + timeout)) point
  while ((SECONDS < deadline)); do
    point="$(ui_query "$(dump_ui)" text "$text")"
    if [[ "$gone" == 0 && -n "$point" ]]; then
      echo "found '$text' at ($point)"
      return
    fi
    if [[ "$gone" == 1 && -z "$point" ]]; then
      echo "'$text' is gone"
      return
    fi
    sleep 1
  done
  die "timed out after ${timeout}s waiting for '$text'$([[ "$gone" == 1 ]] && echo ' to disappear')"
}

logcat() {
  require_device
  local all=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --all) all=1; shift ;;
      --clear) adb logcat -c; echo "logcat cleared"; return ;;
      *) usage ;;
    esac
  done
  if [[ "$all" == 1 ]]; then
    adb logcat -d
    return
  fi
  local pid
  pid="$(adb shell pidof "$PACKAGE" 2>/dev/null | tr -d '\r' || true)"
  if [[ -n "$pid" ]]; then
    adb logcat -d --pid="$pid"
  else
    echo "($PACKAGE is not running; showing bocr's tagged lines)" >&2
    adb logcat -d -s Bocr BocrScan BocrCamera BocrTts BocrListen BocrTessdata
  fi
  # Crashes (any process) live in their own buffer.
  local crashes
  crashes="$(adb logcat -d -b crash)"
  if [[ -n "$crashes" ]]; then
    echo "--- crash buffer ---"
    echo "$crashes"
  fi
}

# --- installing on a phone ------------------------------------------------------

SHARE_DIR="$STATE_DIR/share"
# 8344 rather than 8000: other projects' share servers use 8000.
SHARE_PORT="${ANDROID_SHARE_PORT:-8344}"

# Scan diagnostics from the debug app: a TLS receiver on this machine. Its
# certificate (pinned by the app) and token live outside the repository; `share`
# bakes the address, token and pin into the debug APK, so the phone needs no setup.
FEEDBACK_CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}/bocr/feedback"
FEEDBACK_DIR="$ROOT_DIR/target/feedback"
FEEDBACK_PORT="${BOCR_FEEDBACK_PORT:-3131}"

feedback_config() {
  if [[ ! -f "$FEEDBACK_CONFIG/cert.pem" || ! -f "$FEEDBACK_CONFIG/token" ]]; then
    mkdir -p "$FEEDBACK_CONFIG"
    chmod 700 "$FEEDBACK_CONFIG"
    (umask 077
      openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
        -days 3650 -subj /CN=bocr-feedback \
        -keyout "$FEEDBACK_CONFIG/key.pem" -out "$FEEDBACK_CONFIG/cert.pem" 2>/dev/null
      head -c 32 /dev/urandom | base64 | tr '+/' '-_' | tr -d '=\n' >"$FEEDBACK_CONFIG/token")
    echo "feedback: made a receiver key in $FEEDBACK_CONFIG" >&2
  fi
}

feedback_pin() {
  openssl x509 -in "$FEEDBACK_CONFIG/cert.pem" -outform der | sha256sum | cut -d' ' -f1
}

# Gradle properties that pair the debug app with this machine's receiver.
feedback_gradle_args() {
  feedback_config
  printf '%s\n' "-Pbocr.feedback.url=https://$(lan_ip):$FEEDBACK_PORT" \
    "-Pbocr.feedback.token=$(cat "$FEEDBACK_CONFIG/token")" \
    "-Pbocr.feedback.pin=$(feedback_pin)"
}

feedback_running() {
  [[ -f "$FEEDBACK_DIR/receiver.pid" ]] && kill -0 "$(cat "$FEEDBACK_DIR/receiver.pid")" 2>/dev/null
}

feedback() {
  case "${1:-start}" in
    start)
      feedback_config
      mkdir -p "$FEEDBACK_DIR/inbox"
      if ! feedback_running; then
        nohup python3 -I "$ROOT_DIR/scripts/feedback-receiver.py" --port "$FEEDBACK_PORT" \
          --config "$FEEDBACK_CONFIG" --inbox "$FEEDBACK_DIR/inbox" \
          >>"$FEEDBACK_DIR/receiver.log" 2>&1 &
        echo $! >"$FEEDBACK_DIR/receiver.pid"
        sleep 1
        feedback_running || {
          tail -3 "$FEEDBACK_DIR/receiver.log" >&2
          die "the feedback receiver did not start (port $FEEDBACK_PORT; BOCR_FEEDBACK_PORT picks another the firewall allows)"
        }
      fi
      echo "feedback receiver: https://$(lan_ip):$FEEDBACK_PORT -> $FEEDBACK_DIR/inbox"
      ;;
    stop)
      feedback_running && kill "$(cat "$FEEDBACK_DIR/receiver.pid")" || true
      rm -f "$FEEDBACK_DIR/receiver.pid"
      echo "feedback receiver stopped"
      ;;
    status)
      if feedback_running; then
        echo "feedback receiver: running on port $FEEDBACK_PORT (pid $(cat "$FEEDBACK_DIR/receiver.pid"))"
      else
        echo "feedback receiver: stopped"
      fi
      [[ -f "$FEEDBACK_DIR/inbox/INDEX.txt" ]] && tail -5 "$FEEDBACK_DIR/inbox/INDEX.txt"
      true
      ;;
    inbox) echo "$FEEDBACK_DIR/inbox" ;;
    *) die "usage: $0 feedback [start | stop | status | inbox]" ;;
  esac
}

# The release signing key: outside the repository, readable only by you.
KEYSTORE_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/bocr/android"
KEYSTORE="$KEYSTORE_DIR/release.jks"
KEYSTORE_PASSWORD="$KEYSTORE_DIR/release.password"

keystore() {
  if [[ -f "$KEYSTORE" ]]; then
    echo "release keystore: $KEYSTORE (password in $KEYSTORE_PASSWORD)"
    return
  fi
  mkdir -p "$KEYSTORE_DIR"
  chmod 700 "$KEYSTORE_DIR"
  (umask 077 && head -c 24 /dev/urandom | base64 | tr -d '/+=' >"$KEYSTORE_PASSWORD")
  local password
  password="$(cat "$KEYSTORE_PASSWORD")"
  keytool -genkeypair -keystore "$KEYSTORE" -storetype PKCS12 -alias bocr \
    -keyalg EC -groupname secp256r1 -validity 10000 -dname "CN=bocr" \
    -storepass "$password" -keypass "$password" >/dev/null
  chmod 600 "$KEYSTORE"
  echo "release keystore: $KEYSTORE (password in $KEYSTORE_PASSWORD)"
  echo "Back both up: apps signed with this key can only be updated by builds signed with it."
}

# A signed release APK. The key comes from BOCR_ANDROID_KEYSTORE (and its password
# variables, as CI sets them) or else this machine's `keystore`. A release build without
# a key comes out unsigned, which no phone installs, so the signature is checked here.
# Prints the APK's path last.
release_apk() {
  local version="" version_code="" abi="arm64-v8a"
  while [[ $# -gt 1 ]]; do
    case "$1" in
      --version) version="$2"; shift 2 ;;
      --version-code) version_code="$2"; shift 2 ;;
      --abi) abi="$2"; shift 2 ;;
      *) die "usage: $0 release-apk [--version V] [--version-code N] [--abi ABI] DIR" ;;
    esac
  done
  [[ $# -eq 1 ]] || die "usage: $0 release-apk [--version V] [--version-code N] [--abi ABI] DIR"
  local out="$1"
  if [[ -z "${BOCR_ANDROID_KEYSTORE:-}" ]]; then
    [[ -f "$KEYSTORE" ]] || die "no release key: set BOCR_ANDROID_KEYSTORE or run '$0 keystore'"
    export BOCR_ANDROID_KEYSTORE="$KEYSTORE"
    BOCR_ANDROID_KEYSTORE_PASSWORD="$(cat "$KEYSTORE_PASSWORD")"
    export BOCR_ANDROID_KEYSTORE_PASSWORD
  fi
  [[ -n "$version" ]] || version="$(python3 -I -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1],"rb"))["workspace"]["package"]["version"])' "$ROOT_DIR/Cargo.toml")-dev.$(git -C "$ROOT_DIR" rev-parse --short HEAD)"
  # Commits on the built history only grow, so later builds always update earlier ones.
  [[ -n "$version_code" ]] || version_code="$(git -C "$ROOT_DIR" rev-list --count HEAD)"
  local built="$APP_DIR/app/build/outputs/apk/release/app-release.apk"
  rm -f "$built" "$APP_DIR/app/build/outputs/apk/release/app-release-unsigned.apk"
  (cd "$APP_DIR" && ./gradlew --console=plain "-Pbocr.android.abis=$abi" \
    "-Pbocr.android.versionName=$version" "-Pbocr.android.versionCode=$version_code" \
    generateUniffiKotlinBindings :app:assembleRelease) >&2
  [[ -f "$built" ]] || die "the release build came out unsigned"
  local apksigner
  apksigner="$(ls "$ANDROID_HOME"/build-tools/*/apksigner | tail -1)"
  "$apksigner" verify --print-certs "$built" | grep -m1 'SHA-256' >&2 ||
    die "the release APK's signature does not verify"
  mkdir -p "$out"
  local apk="$out/bocr-android-$version-$abi.apk"
  cp "$built" "$apk"
  echo "signed APK (version $version, code $version_code, $(du -h "$apk" | cut -f1)):" >&2
  echo "$apk"
}

# This machine's address on the network a phone shares with it.
lan_ip() {
  ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p'
}

share() {
  if [[ "${1:-}" == stop ]]; then
    [[ -f "$SHARE_DIR/server.pid" ]] && kill "$(cat "$SHARE_DIR/server.pid")" 2>/dev/null || true
    rm -f "$SHARE_DIR/server.pid"
    echo "stopped serving the APK"
    return
  fi
  local release=0
  if [[ "${1:-}" == --release ]]; then
    release=1
    shift
  fi
  local abi="${1:-arm64-v8a}"
  mkdir -p "$SHARE_DIR"
  if [[ "$release" == 1 ]]; then
    local built
    built="$(release_apk --abi "$abi" "$SHARE_DIR/release" | tail -1)"
    cp "$built" "$SHARE_DIR/bocr.apk"
  else
    # The debug app sends its scan diagnostics to this machine.
    feedback start
    local pairing=()
    mapfile -t pairing < <(feedback_gradle_args)
    (cd "$APP_DIR" && ./gradlew --console=plain "-Pbocr.android.abis=$abi" \
      -Pbocr.android.cargoRelease=true "${pairing[@]}" generateUniffiKotlinBindings :app:assembleDebug)
    cp "$APP_DIR/app/build/outputs/apk/debug/app-debug.apk" "$SHARE_DIR/bocr.apk"
  fi
  if [[ ! -f "$SHARE_DIR/server.pid" ]] || ! kill -0 "$(cat "$SHARE_DIR/server.pid")" 2>/dev/null; then
    nohup python3 -m http.server "$SHARE_PORT" --bind 0.0.0.0 --directory "$SHARE_DIR" \
      >"$SHARE_DIR/server.log" 2>&1 &
    echo $! >"$SHARE_DIR/server.pid"
    sleep 1
    kill -0 "$(cat "$SHARE_DIR/server.pid")" 2>/dev/null || {
      tail -1 "$SHARE_DIR/server.log" >&2
      die "could not serve on port $SHARE_PORT (set ANDROID_SHARE_PORT to a free port the firewall allows)"
    }
  fi
  local url
  url="http://$(lan_ip):$SHARE_PORT/bocr.apk"
  echo "APK ($abi, $(du -h "$SHARE_DIR/bocr.apk" | cut -f1)): $url"
  echo "Scan with the phone's camera (same Wi-Fi), open it in the browser, then allow"
  echo "installs from the browser when Android asks. '$0 share stop' stops serving."
  qrencode -t ansiutf8 -m 2 "$url"
}

run_unit_tests() {
  gradle generateUniffiKotlinBindings :app:testDebugUnitTest "$@"
}

run_tests() {
  require_device
  local results="$APP_DIR/app/build/outputs/androidTest-results/connected"
  rm -rf "$results"
  local status=0
  # Gradle uninstalls the app after instrumented tests unless told not to; keep it, so
  # `launch` still works afterwards.
  gradle generateUniffiKotlinBindings :app:connectedDebugAndroidTest \
    -Pandroid.injected.androidTest.leaveApksInstalledAfterRun=true "$@" || status=$?
  # Gradle prints no per-test results; summarize its JUnit reports.
  python3 -I - "$results" <<'PY'
import pathlib
import sys
import xml.etree.ElementTree as ET

for report in sorted(pathlib.Path(sys.argv[1]).rglob("TEST-*.xml")):
    for case in ET.parse(report).getroot().iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        outcome = "skipped" if case.find("skipped") is not None else "FAILED" if problem is not None else "passed"
        print(f"{outcome:7}  {case.get('classname')}.{case.get('name')}")
        if problem is not None:
            text = (problem.get("message") or problem.text or "").strip().splitlines()
            print("         " + (text[0][:200] if text else ""))
PY
  return "$status"
}

case "${1:-}" in
  start) shift; start "$@" ;;
  stop) stop ;;
  status) status ;;
  install) install ;;
  launch) shift; launch "$@" ;;
  screenshot) shift; screenshot "$@" ;;
  ui) ui ;;
  tap) shift; tap "$@" ;;
  type) shift; type_text "$@" ;;
  key) shift; key "$@" ;;
  wait) shift; wait_for "$@" ;;
  logcat) shift; logcat "$@" ;;
  test) shift; run_tests "$@" ;;
  unit-test) shift; run_unit_tests "$@" ;;
  gradle) shift; gradle "$@" ;;
  share) shift; share "$@" ;;
  keystore) keystore ;;
  release-apk) shift; release_apk "$@" ;;
  phone) shift; phone "$@" ;;
  feedback) shift; feedback "$@" ;;
  *) usage ;;
esac
