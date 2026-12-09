#!/usr/bin/env python3
"""Receives scan diagnostics from the bocr debug app over the LAN.

Started by `scripts/android.sh feedback start` (and `share`). HTTPS with a
self-signed certificate that the app pins by SHA-256, plus a bearer token; both
are baked into the debug APK at build time, so the phone needs no setup.

  GET  /ping                        -> 200 "bocr-feedback"
  POST /upload?name=<file>.zip      -> body is a zip; saved and unpacked into
                                       <inbox>/<timestamp>-<name>/

Every upload is unpacked (paths are confined to its folder) and summarized in
SUMMARY.txt next to the files, and listed in <inbox>/INDEX.txt.
"""

from __future__ import annotations

import argparse
import hmac
import http.server
import json
import re
import shutil
import ssl
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

MAX_UPLOAD = 2 * 1024 * 1024 * 1024
CHUNK = 1 << 20


def safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(name).name).strip(".-")
    return (stem[:-4] if stem.endswith(".zip") else stem)[:80] or "upload"


def extract(archive: Path, dest: Path) -> int:
    """Unpacks `archive` into `dest`, refusing entries that escape it."""
    root = dest.resolve()
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"unsafe path in zip: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, CHUNK)
            count += 1
    return count


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def summarize(folder: Path) -> str:
    """A human-readable digest of one upload (sessions and notes)."""
    lines = [f"upload: {folder.name}"]
    device = load_json(next(folder.rglob("device.json"), folder / "-"))
    if device:
        lines.append(
            "device: {model} (Android {android}), app {app} ({code})".format(
                model=device.get("model"),
                android=device.get("android"),
                app=device.get("app_version"),
                code=device.get("app_version_code"),
            )
        )
    for complete in sorted(folder.rglob("complete.json")):
        session = complete.parent
        summary = load_json(complete) or {}
        stills = len(list(session.glob("still-*.jpg")))
        lines.append("")
        lines.append(
            f"== {session.relative_to(folder)}: {stills} stills, "
            f"{summary.get('observations')} page shots, {summary.get('pages')} pages, "
            f"{summary.get('pages_done')} done"
        )
        events = session / "events.jsonl"
        if events.exists():
            lines.append("-- what the user was told:")
            for raw in events.read_text().splitlines():
                event = load_json_line(raw)
                if event:
                    lines.append(f"   {event.get('event')}")
        for page in load_json(session / "pages.json") or []:
            text = [line[0] for line in page.get("lines", [])]
            lines.append(
                f"-- p. {page.get('label') or '?'} [{page.get('grade')}, "
                f"{'done' if page.get('complete') else 'NOT done'}, completeness "
                f"{page.get('completeness')}] shots {page.get('shots')}"
            )
            for line in text[:3]:
                lines.append(f"     | {line}")
            if len(text) > 3:
                lines.append(f"     | ... {len(text) - 3} more lines")
    for note in sorted(folder.rglob("note*.json")):
        data = load_json(note) or {}
        lines.append("")
        lines.append(f"== NOTE ({note.relative_to(folder)}): {data.get('text')}")
        for key in ("screen", "book_id", "page_key", "label"):
            if data.get(key) is not None:
                lines.append(f"   {key}: {data[key]}")
    return "\n".join(lines) + "\n"


def load_json_line(raw: str):
    try:
        return json.loads(raw)
    except ValueError:
        return None


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "bocr-feedback/1"
    token: bytes = b""
    inbox: Path = Path(".")

    def log_message(self, fmt, *args):
        sys.stdout.write(f"{time.strftime('%H:%M:%S')} {self.address_string()} {fmt % args}\n")
        sys.stdout.flush()

    def reply(self, status: int, body: str) -> None:
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self) -> bool:
        header = self.headers.get("Authorization", "")
        given = header.removeprefix("Bearer ").encode()
        return header.startswith("Bearer ") and hmac.compare_digest(given, self.token)

    def do_GET(self):
        if urlparse(self.path).path == "/ping":
            self.reply(200, "bocr-feedback")
        else:
            self.reply(404, "not found")

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/upload":
            return self.reply(404, "not found")
        if not self.authorized():
            return self.reply(401, "unauthorized")
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if length < 0 or length > MAX_UPLOAD:
            return self.reply(411 if length < 0 else 413, "bad length")
        name = safe_name(parse_qs(url.query).get("name", ["upload.zip"])[0])
        stamp = time.strftime("%Y%m%d-%H%M%S")
        with tempfile.NamedTemporaryFile(dir=self.inbox, suffix=".zip.part", delete=False) as part:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(CHUNK, remaining))
                if not chunk:
                    break
                part.write(chunk)
                remaining -= len(chunk)
            part_path = Path(part.name)
        if remaining > 0:
            part_path.unlink(missing_ok=True)
            return self.reply(400, "upload cut short")
        folder = self.inbox / f"{stamp}-{name}"
        suffix = 1
        while folder.exists():
            suffix += 1
            folder = self.inbox / f"{stamp}-{name}-{suffix}"
        try:
            folder.mkdir(parents=True)
            files = extract(part_path, folder)
        except (zipfile.BadZipFile, ValueError, OSError) as error:
            shutil.rmtree(folder, ignore_errors=True)
            part_path.unlink(missing_ok=True)
            self.log_message("rejected %s: %s", name, error)
            return self.reply(400, f"bad zip: {error}")
        part_path.unlink(missing_ok=True)
        summary = summarize(folder)
        (folder / "SUMMARY.txt").write_text(summary)
        with open(self.inbox / "INDEX.txt", "a") as index:
            first = summary.splitlines()[1:2] or [""]
            index.write(f"{folder.name}\t{files} files\t{first[0]}\n")
        self.log_message("saved %s (%d files, %d bytes)", folder, files, length)
        self.reply(200, json.dumps({"saved": folder.name, "files": files}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=3131)
    parser.add_argument("--config", type=Path, required=True, help="dir with cert.pem, key.pem, token")
    parser.add_argument("--inbox", type=Path, required=True)
    parser.add_argument("--summarize", type=Path, help="print the summary of an inbox folder and exit")
    args = parser.parse_args()
    if args.summarize:
        sys.stdout.write(summarize(args.summarize))
        return 0
    args.inbox.mkdir(parents=True, exist_ok=True)
    Handler.token = (args.config / "token").read_text().strip().encode()
    Handler.inbox = args.inbox
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(args.config / "cert.pem", args.config / "key.pem")
    server = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    print(f"bocr feedback receiver on https://0.0.0.0:{args.port}, inbox {args.inbox}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
