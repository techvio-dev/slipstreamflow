"""Fetch the playback demo data (if missing), check it, and serve the viewer.

    python3 scripts/dev/playback_serve.py          # or: make playback
    python3 scripts/dev/playback_serve.py --port 9000 --no-browser

Standard library only. The JSON files live in the `playback-data` GitHub release (the repo is
private, so the download uses the GitHub CLI `gh`, logged in with an account that can read the
repo). Checksums are pinned in docs/demo/playback/data.sha256.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "docs" / "demo" / "playback"
DATA = ROOT / "data"
SUMS = ROOT / "data.sha256"
TAG = "playback-data"
REPO = "techvio-dev/slipstreamflow"


def expected() -> dict[str, str]:
    out = {}
    for line in SUMS.read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            out[name] = digest
    return out


def bad_files(want: dict[str, str]) -> list[str]:
    return [n for n, d in want.items()
            if not (DATA / n).is_file() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != d]


def fetch(names: list[str]) -> None:
    if not shutil.which("gh"):
        sys.exit("The demo data is missing and the GitHub CLI `gh` is not installed.\n"
                 "Install it (https://cli.github.com), run `gh auth login`, then rerun this command.\n"
                 f"Or download the JSON files from https://github.com/{REPO}/releases/tag/{TAG}\n"
                 f"into {DATA}/")
    DATA.mkdir(parents=True, exist_ok=True)
    cmd = ["gh", "release", "download", TAG, "-R", REPO, "-D", str(DATA), "--clobber"]
    for n in names:
        cmd += ["-p", n]
    print("Downloading", ", ".join(names), "...")
    if subprocess.run(cmd).returncode:
        sys.exit("Download failed. Check `gh auth status` and that your account can read the repo.")


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    want = expected()
    missing = bad_files(want)
    if missing:
        fetch(missing)
        still = bad_files(want)
        if still:
            sys.exit(f"Checksum mismatch after download: {', '.join(still)}")
    print(f"Data OK ({len(want)} races).")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    with http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler) as srv:
        url = f"http://127.0.0.1:{a.port}/"
        print(f"Serving the playback viewer at {url}  (guided tour: {url}?tour=1)  Ctrl-C to stop.")
        if not a.no_browser:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
