"""Print an arena rejection-rate table: python -m scripts.show_arena <json>"""
import json, sys
r = json.load(open(sys.argv[1]))
res = r.get("results", [{}])
print("wall_s", r.get("wall_s"), "| windows train/test:", res[0].get("n_train_windows"), res[0].get("n_test_windows"))
for k, v in r["rejection_rates"].items():
    row = [f"{k:20s}"]
    for d in ("F2L", "L2F"):
        x = v[d]
        rr = x.get("reject_vs_refit_placebo", float("nan"))
        gr = x.get("mean_gain_vs_refit_placebo_pct", float("nan"))
        row.append(f"{d} rej sum/plac/refit={x['reject_vs_summary']:.2f}/{x['reject_vs_placebo']:.2f}/{rr:.2f} "
                   f"gain sum={x['mean_gain_vs_summary_pct']:+.2f}% refit={gr:+.2f}%")
    print(" | ".join(row))
