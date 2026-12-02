"""Report figure: Regime-A false alarms of the three real families (issue #11, PR #44; for #17).

One dot per replication: the relative gain from rival history in a simulator where the cars do not
interact, so the true gain is zero. Filled dots are false alarms (one-sided p < 0.05).

usage: python -m scripts.plot_arena_families [--out artifacts/experiments/arena_families_regimeA.png]
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ART

INK, MUTED, GRID, ALARM = "#191919", "#666666", "#e6e6e6", "#257de0"
ORDER = [("kinxgb", "Kin-XGBoost"), ("stgnn", "ST-GNN-SSM"), ("flow", "SlipstreamFlow")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ART / "experiments" / "arena_families_regimeA.png"))
    a = ap.parse_args()
    df = pd.read_csv(ART / "experiments" / "arena_families_full_schedule.csv")
    df = df[df["run"] == "A"]
    fig, ax = plt.subplots(figsize=(6.4, 2.5), dpi=200)
    rng = np.random.default_rng(0)
    for row, (key, name) in enumerate(ORDER):
        d = df[df["family"] == key].sort_values("rep")
        y = len(ORDER) - 1 - row
        jit = y + rng.uniform(-0.16, 0.16, len(d))
        sig = (d["p_episode"] < 0.05).to_numpy()
        g = d["rel_gain_pct"].to_numpy()
        ax.scatter(g[~sig], jit[~sig], s=26, facecolors="white", edgecolors=MUTED, linewidths=1.1, zorder=3)
        ax.scatter(g[sig], jit[sig], s=26, facecolors=ALARM, edgecolors="white", linewidths=0.8, zorder=4)
        ax.text(1.02, y, f"{int(sig.sum())} of {len(d)}", transform=ax.get_yaxis_transform(), va="center",
                ha="left", fontsize=9, color=INK)
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([n for _, n in ORDER][::-1], fontsize=9, color=INK)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    ax.set_xlabel("Gain from rival history in each replication (%); the true gain is 0", fontsize=8.5, color=MUTED)
    ax.text(1.02, len(ORDER) - 0.42, "False alarms", transform=ax.get_yaxis_transform(), va="bottom", ha="left",
            fontsize=8.5, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(axis="both", length=0, labelsize=8.5, colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.scatter([], [], s=26, facecolors=ALARM, edgecolors="white", label="False alarm (p < 0.05)")
    ax.scatter([], [], s=26, facecolors="white", edgecolors=MUTED, linewidths=1.1, label="Not significant")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False, fontsize=8.5, handletextpad=0.2)
    fig.subplots_adjust(left=0.2, right=0.84, bottom=0.2, top=0.86)
    fig.savefig(a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
