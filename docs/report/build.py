#!/usr/bin/env python3
"""Compile docs/report/report.tex into docs/report/SlipstreamFlow_report.pdf.

Usage:
    python3 docs/report/build.py
    make report

Uses ``pdflatex`` when available on PATH, otherwise falls back to ``tectonic``.
Cleans temporary auxiliary files after a successful build.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    if shutil.which("pdflatex"):
        for _ in range(2):  # Second pass resolves cross-references and page numbers.
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                cwd=HERE,
                check=True,
                capture_output=True,
            )
        engine = "pdflatex"
    else:
        subprocess.run(["tectonic", "--keep-logs", "report.tex"], cwd=HERE, check=True)
        engine = "tectonic"

    shutil.move(HERE / "report.pdf", HERE / "SlipstreamFlow_report.pdf")
    for ext in (".aux", ".out", ".log"):
        (HERE / f"report{ext}").unlink(missing_ok=True)
    print(f"wrote {HERE / 'SlipstreamFlow_report.pdf'} with {engine}")


if __name__ == "__main__":
    main()
