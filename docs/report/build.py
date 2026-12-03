#!/usr/bin/env python3
"""Compile docs/report/report.tex into docs/report/SlipstreamFlow_report.pdf.

usage: python3 docs/report/build.py
Uses pdflatex when it is on PATH, otherwise tectonic. report.tex is the source to edit;
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


def main():
    if shutil.which("pdflatex"):
        for _ in range(2):                     # second pass resolves figure references
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                           cwd=HERE, check=True, capture_output=True)
        engine = "pdflatex"
    else:
        subprocess.run(["tectonic", "--keep-logs", "report.tex"], cwd=HERE, check=True)
        engine = "tectonic"
    shutil.move(HERE / "report.pdf", HERE / "SlipstreamFlow_report.pdf")
    for ext in (".aux", ".out"):
        (HERE / f"report{ext}").unlink(missing_ok=True)
    print(f"wrote {HERE / 'SlipstreamFlow_report.pdf'} with {engine}")


if __name__ == "__main__":
    main()
