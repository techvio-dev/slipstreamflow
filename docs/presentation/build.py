#!/usr/bin/env python3
"""Compile docs/presentation/slides.tex into docs/presentation/SlipstreamFlow_slides.pdf.

Usage:
    python3 docs/presentation/build.py
    make slides

Uses ``pdflatex`` when available on PATH, otherwise falls back to ``tectonic``.
Cleans temporary Beamer auxiliary files after a successful build.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    if shutil.which("pdflatex"):
        for _ in range(2):  # Second pass resolves total frame count.
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "slides.tex"],
                cwd=HERE,
                check=True,
                capture_output=True,
            )
        engine = "pdflatex"
    else:
        subprocess.run(["tectonic", "--keep-logs", "slides.tex"], cwd=HERE, check=True)
        engine = "tectonic"

    shutil.move(HERE / "slides.pdf", HERE / "SlipstreamFlow_slides.pdf")
    for ext in (".aux", ".log", ".nav", ".out", ".snm", ".toc", ".vrb"):
        (HERE / f"slides{ext}").unlink(missing_ok=True)
    print(f"wrote {HERE / 'SlipstreamFlow_slides.pdf'} with {engine}")


if __name__ == "__main__":
    main()
