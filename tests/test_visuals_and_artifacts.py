"""Integrity checks verifying all report visuals, demos, and final aggregate artifacts remain intact."""
from __future__ import annotations

import json

import pandas as pd

from src.config import ART, ROOT
from src.models.registry import load_run_metadata


def test_all_visuals_and_demo_assets_present():
    required_visuals = [
        ART / "figures" / "monza_replay.html",
        ART / "figures" / "pilot_demos.html",
        ART / "figures" / "img" / "demo_overtake.gif",
        ART / "figures" / "img" / "monza_prefix.mp4",
        ART / "figures" / "img" / "monza_reveal.mp4",
        ART / "figures" / "img" / "gap_residuals.png",
        ART / "experiments" / "arena_families_regimeA.png",
        ART / "nfe_study" / "full" / "nfe_pareto.png",
        ROOT / "docs" / "report" / "report.tex",
        ROOT / "docs" / "report" / "SlipstreamFlow_report.pdf",
        ROOT / "docs" / "report" / "fig" / "pilot_gap_audit.png",
        ROOT / "docs" / "report" / "fig" / "arena_families_regimeA.png",
        ROOT / "docs" / "report" / "fig" / "nfe_pareto.png",
        ROOT / "docs" / "presentation" / "slides.tex",
        ROOT / "docs" / "presentation" / "SlipstreamFlow_slides.pdf",
        ROOT / "docs" / "presentation" / "PRESENTER_GUIDE.md",
        ROOT / "docs" / "demo" / "playback" / "index.html",
        ROOT / "docs" / "demo" / "playback" / "data.sha256",
    ]
    for path in required_visuals:
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty visual asset: {path}"


def test_final_report_artifacts_and_run_metadata_load_cleanly():
    # Signed 2025 primary result (+1.60%, one-sided p = 0.034).
    test_signed = json.loads((ART / "test_eval" / "full" / "analysis_test_signed.json").read_text())
    assert test_signed["selected_family"] == "flow"
    assert abs(test_signed["primary"]["rel_gain_pct"] - 1.60) < 0.05

    # 2024 validation summary, frozen calibration, arena CSV, NFE study, and RL results.
    val_summary = json.loads((ART / "test_eval" / "full" / "val_summary.json").read_text())
    assert "flow_actual_F2L" in val_summary["seed_means"]

    cal = json.loads((ART / "experiments" / "validation_calibration_2024.json").read_text())
    assert len(cal["runs"]) == 36 and len(cal["races"]) == 24

    arena_df = pd.read_csv(ART / "experiments" / "arena_families_full_schedule.csv")
    assert len(arena_df[arena_df["run"] == "A"]) == 60

    # Consolidated run summary resolves all 78 full-study runs via load_run_metadata().
    summary_all = json.loads((ART / "runs" / "full_runs_summary.json").read_text())
    assert len(summary_all) == 78
    for name in ("flow_actual_F2L_s0", "stgnn_actual_F2L_s1", "kinxgb_summary_L2F_s2"):
        meta = load_run_metadata("full", name)
        assert meta["run"] == name and "selected" in meta["temperature"]
