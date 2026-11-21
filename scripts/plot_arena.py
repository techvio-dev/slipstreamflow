"""Figure: Regime A/B/C rejection rates for each contrast and forecaster (arena, alpha=0.05)."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
art = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts") / "stage3_arena"
R = json.loads((art / "arena_power_ridge.json").read_text())["rejection_rates"]
M = json.loads((art / "arena_power_mlp_refit.json").read_text())["rejection_rates"]
keys = list(R.keys())
lab = [k.replace("_gamma_", " γ=").replace("B_LF", "B L→F").replace("B_FL", "B F→L") for k in keys]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, d in zip(axes, ("F2L", "L2F")):
    x = np.arange(len(keys)); w = 0.2
    series = [("ridge: vs retrained summary", [R[k][d]["reject_vs_summary"] for k in keys]),
              ("MLP: vs retrained summary", [M[k][d]["reject_vs_summary"] for k in keys]),
              ("MLP: vs test-time placebo", [M[k][d]["reject_vs_placebo"] for k in keys]),
              ("MLP: vs refit placebo (CRT)", [M[k][d]["reject_vs_refit_placebo"] for k in keys])]
    for i, (nm, ys) in enumerate(series):
        ax.bar(x + (i - 1.5) * w, ys, w, label=nm)
    ax.axhline(0.05, color="k", lw=0.8, ls="--")
    ax.axvspan(-0.5, 0.5, color="0.9", zorder=-1); ax.axvspan(6.5, 8.5, color="0.95", zorder=-1)
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=35, ha="right", fontsize=8)
    ax.set_title({"F2L": "follower history → leader future (primary)", "L2F": "leader history → follower future"}[d], fontsize=10)
axes[0].set_ylabel("rejection rate (α = 0.05, 8 replications)")
axes[0].legend(fontsize=7, loc="upper center")
fig.suptitle("Arena calibrated on 2023 Bahrain: A = independent null (shaded), B = true coupling, C = hidden confounders", fontsize=10)
fig.tight_layout(); fig.savefig(art / "arena_rejection_rates.png", dpi=140)
print("ok")
