"""Fetch the playback demo data (if missing), verify SHA-256 sums, and serve the viewer.

Standard library only. The JSON files live in the ``playback-data`` GitHub release
and are fetched with the GitHub CLI ``gh``; checksums are pinned in
``docs/demo/playback/data.sha256``.

Usage:
    python3 scripts/demo/playback_serve.py          # or: make playback
    python3 scripts/demo/playback_serve.py --port 9000 --no-browser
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
    """Parse ``docs/demo/playback/data.sha256`` into ``{filename: sha256_hex}``."""
    checksums: dict[str, str] = {}
    for line in SUMS.read_text().splitlines():
        if line.strip():
            digest, filename = line.split()
            checksums[filename] = digest
    return checksums


def bad_files(want: dict[str, str]) -> list[str]:
    """Return filenames that are missing or fail SHA-256 verification."""
    return [
        filename
        for filename, digest in want.items()
        if not (DATA / filename).is_file()
        or hashlib.sha256((DATA / filename).read_bytes()).hexdigest() != digest
    ]


def fetch(names: list[str]) -> None:
    """Download missing playback JSONs from the ``playback-data`` GitHub release."""
    if not shutil.which("gh"):
        sys.exit(
            "The demo data is missing and the GitHub CLI `gh` is not installed.\n"
            "Install it (https://cli.github.com), run `gh auth login`, then rerun this command.\n"
            f"Or download the JSON files from https://github.com/{REPO}/releases/tag/{TAG}\n"
            f"into {DATA}/"
        )

    DATA.mkdir(parents=True, exist_ok=True)
    cmd = ["gh", "release", "download", TAG, "-R", REPO, "-D", str(DATA), "--clobber"]
    for filename in names:
        cmd += ["-p", filename]

    print("Downloading", ", ".join(names), "...")
    if subprocess.run(cmd).returncode:
        sys.exit("Download failed. Check `gh auth status` and that your account can read the repo.")


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    want = expected()
    missing = bad_files(want)
    if missing:
        fetch(missing)
        still_bad = bad_files(want)
        if still_bad:
            sys.exit(f"Checksum mismatch after download: {', '.join(still_bad)}")

    print(f"Data OK ({len(want)} races).")

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Serving the playback viewer at {url}  (guided tour: {url}?tour=1)  Ctrl-C to stop.")
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
