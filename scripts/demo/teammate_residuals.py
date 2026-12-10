"""Exploratory teammate-residual analysis on the 2024 validation split.

Tests whether a driver systematically beats the models' 8 s progress forecast
more than their teammate does. Uses ONLY 2024 validation predictions (never the
locked 2025 test split).

Residual ``r = true_8s_progress - forecast_median`` (metres; positive means the
car travelled further than forecast). Because the models never receive driver
or team identity, confounders are controlled as follows:
  * **Car pace**     — teammates are paired within the same race.
  * **Track & role** — residuals are centred on the field mean for each (race, role).
  * **Overlap**      — 95% CIs use a battle-level Poisson bootstrap (2,000 draws).
  * **Outliers**     — reported both raw and winsorized at 2nd–98th percentile.
  * **Model choice** — reported per family and as the 3-family consensus.

Usage:
    F1_CACHE=... python -m scripts.demo.teammate_residuals slipstreamflow_val_predictions_2024.npz \\
        --out artifacts/experiments/teammate_residuals_2024.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import CACHE


FAMS = ["flow", "stgnn", "kinxgb"]
COLS = FAMS + ["cons"]
N_BOOT = 2000

RACE_ORDER_2024 = [
    "2024_Bahrain", "2024_SaudiArabian", "2024_Australian", "2024_Japanese",
    "2024_Chinese", "2024_Miami", "2024_EmiliaRomagna", "2024_Monaco",
    "2024_Canadian", "2024_Spanish", "2024_Austrian", "2024_British",
    "2024_Hungarian", "2024_Belgian", "2024_Dutch", "2024_Italian",
    "2024_Azerbaijan", "2024_Singapore", "2024_UnitedStates", "2024_MexicoCity",
    "2024_SãoPaulo", "2024_LasVegas", "2024_Qatar", "2024_AbuDhabi",
]

BASE_LINEUP_2024 = {
    "VER": "Red Bull Racing", "PER": "Red Bull Racing",
    "LEC": "Ferrari",         "SAI": "Ferrari",
    "HAM": "Mercedes",        "RUS": "Mercedes",
    "NOR": "McLaren",         "PIA": "McLaren",
    "ALO": "Aston Martin",    "STR": "Aston Martin",
    "GAS": "Alpine",          "OCO": "Alpine",
    "ALB": "Williams",        "SAR": "Williams",
    "TSU": "RB",              "RIC": "RB",
    "BOT": "Kick Sauber",     "ZHO": "Kick Sauber",
    "MAG": "Haas F1 Team",    "HUL": "Haas F1 Team",
}


def lineups() -> dict[str, dict[str, str]]:
    """Return 2024 race-by-race ``{driver: team}`` maps accounting for mid-season substitutions."""
    schedule_lineups: dict[str, dict[str, str]] = {}

    for race_idx, race_id in enumerate(RACE_ORDER_2024):
        teams = dict(BASE_LINEUP_2024)

        if race_id == "2024_SaudiArabian":
            teams.pop("SAI")
            teams["BEA"] = "Ferrari"
        if race_id in ("2024_Azerbaijan", "2024_SãoPaulo"):
            teams.pop("MAG")
            teams["BEA"] = "Haas F1 Team"
        if race_idx >= RACE_ORDER_2024.index("2024_Italian"):
            teams.pop("SAR")
            teams["COL"] = "Williams"
        if race_idx >= RACE_ORDER_2024.index("2024_UnitedStates"):
            teams.pop("RIC")
            teams["LAW"] = "RB"
        if race_id == "2024_AbuDhabi":
            teams.pop("OCO")
            teams["DOO"] = "Alpine"

        schedule_lineups[race_id] = teams

    return schedule_lineups


def residuals(npz_path: str) -> pd.DataFrame:
    """Compute per-window, per-driver 8 s forecast residuals across all three families."""
    archive = np.load(npz_path)
    meta = pd.read_parquet(
        CACHE / "dataset" / "full" / "val" / "meta.parquet",
        columns=["race_id", "battle_id", "leader_id", "follower_id"],
    )
    rows = meta.iloc[archive["window_idx"]].reset_index(drop=True)

    assert (rows["race_id"].to_numpy() == archive["race_id"]).all()
    assert (rows["battle_id"].to_numpy() == archive["battle_id"]).all()
    assert list(archive["quantiles"]).index(0.5) == 3

    parts = []
    # F2L forecasts the leader; L2F forecasts the follower.
    for direction, role, driver_col in (("F2L", "leader", "leader_id"), ("L2F", "follower", "follower_id")):
        family_residuals = {}
        for fam in FAMS:
            run_keys = sorted(
                k[:-4]
                for k in archive.files
                if k.startswith(f"{fam}_actual_{direction}_s") and k.endswith("__q8")
            )
            truths = [archive[k + "__y8"] for k in run_keys]
            assert run_keys and all(np.allclose(truths[0], y, equal_nan=True) for y in truths), (fam, direction)
            median_pred = np.mean([archive[k + "__q8"][:, 3] for k in run_keys], axis=0)
            family_residuals[fam] = truths[0] - median_pred

        parts.append(
            pd.DataFrame({
                "race": rows["race_id"],
                "battle": rows["battle_id"],
                "driver": rows[driver_col],
                "role": role,
                **family_residuals,
            })
        )

    table = pd.concat(parts, ignore_index=True).dropna()
    table["cons"] = table[FAMS].mean(axis=1)

    teams_by_race = lineups()
    table["team"] = [teams_by_race[r].get(d) for r, d in zip(table["race"], table["driver"])]
    assert table["team"].notna().all(), table.loc[table["team"].isna(), ["race", "driver"]].drop_duplicates()
    return table


def analyse(table: pd.DataFrame, clip: float) -> dict:
    """Estimate per-driver and teammate-contrast residuals with battle-clustered Poisson CIs."""
    df = table.copy()

    # Optional tail clipping followed by field-mean centring within (race, role).
    for col in COLS:
        grouped = df.groupby(["race", "role"])[col]
        if clip:
            lo_q = grouped.transform(lambda v: v.quantile(clip))
            hi_q = grouped.transform(lambda v: v.quantile(1.0 - clip))
            df[col] = df[col].clip(lo_q, hi_q)
        df[col] = df[col] - df.groupby(["race", "role"])[col].transform("mean")

    battle_codes = df["battle"].astype("category").cat.codes.to_numpy()
    poisson_weights = np.random.default_rng(0).poisson(1.0, (N_BOOT, battle_codes.max() + 1)).astype(np.float64)

    def boot_mean(mask: np.ndarray, col: str) -> tuple[float, np.ndarray]:
        agg = (
            pd.DataFrame({"b": battle_codes[mask], "r": df.loc[mask, col].to_numpy()})
            .groupby("b")["r"]
            .agg(["sum", "count"])
        )
        w = poisson_weights[:, agg.index.to_numpy()]
        point = agg["sum"].sum() / agg["count"].sum()
        draws = (w @ agg["sum"].to_numpy()) / np.maximum(w @ agg["count"].to_numpy(), 1.0)
        return float(point), draws

    def summarize_ci(estimate: float, boot_draws: np.ndarray) -> dict:
        lo, hi = np.percentile(boot_draws, [2.5, 97.5])
        p_val = min(1.0, 2.0 * min((boot_draws <= 0.0).mean(), (boot_draws >= 0.0).mean()))
        return {
            "est": round(float(estimate), 2),
            "lo": round(float(lo), 2),
            "hi": round(float(hi), 2),
            "p_two_sided": round(float(p_val), 4),
        }

    # Per-driver summaries.
    driver_summaries = []
    for driver, sub in df.groupby("driver"):
        mask = (df["driver"] == driver).to_numpy()
        driver_summaries.append({
            "driver": driver,
            "teams": sorted(set(sub["team"])),
            "windows": int(mask.sum()),
            "battles": int(sub["battle"].nunique()),
            "races": int(sub["race"].nunique()),
            **{col: summarize_ci(*boot_mean(mask, col)) for col in COLS},
        })

    # Same-race teammate contrasts (precision-weighted across shared races).
    teammate_pairs = []
    for team, sub in df.groupby("team"):
        drivers = sorted(sub["driver"].unique())
        for i in range(len(drivers)):
            for j in range(i + 1, len(drivers)):
                drv_a, drv_b = drivers[i], drivers[j]
                shared_races = sorted(
                    set(sub.loc[sub.driver == drv_a, "race"]) & set(sub.loc[sub.driver == drv_b, "race"])
                )
                pair_rec: dict = {"team": team, "a": drv_a, "b": drv_b, "races": 0, "windows": [0, 0]}

                for col in COLS:
                    weighted_diff = 0.0
                    total_weight = 0.0
                    boot_diff = np.zeros(N_BOOT)
                    n_races_used = 0
                    n_win_a = 0
                    n_win_b = 0

                    for race_id in shared_races:
                        mask_a = ((df.race == race_id) & (df.driver == drv_a) & (df.team == team)).to_numpy()
                        mask_b = ((df.race == race_id) & (df.driver == drv_b) & (df.team == team)).to_numpy()
                        if mask_a.sum() < 20 or mask_b.sum() < 20:
                            continue

                        (est_a, boot_a) = boot_mean(mask_a, col)
                        (est_b, boot_b) = boot_mean(mask_b, col)

                        # Harmonic-mean sample-size weight for this race.
                        weight = 1.0 / (1.0 / mask_a.sum() + 1.0 / mask_b.sum())
                        weighted_diff += weight * (est_a - est_b)
                        total_weight += weight
                        boot_diff += weight * (boot_a - boot_b)
                        n_races_used += 1
                        n_win_a += int(mask_a.sum())
                        n_win_b += int(mask_b.sum())

                    if total_weight:
                        pair_rec[col] = summarize_ci(weighted_diff / total_weight, boot_diff / total_weight)
                        pair_rec["races"] = n_races_used
                        pair_rec["windows"] = [n_win_a, n_win_b]

                if "cons" in pair_rec:
                    pair_rec["families_agree"] = len({np.sign(pair_rec[f]["est"]) for f in FAMS}) == 1
                    teammate_pairs.append(pair_rec)

    # Holm-Bonferroni correction across teammate pairs with >= 5 shared races.
    main_pairs = sorted((p for p in teammate_pairs if p["races"] >= 5), key=lambda p: p["cons"]["p_two_sided"])
    for rank_idx, pair in enumerate(main_pairs):
        pair["holm_reject_5pct"] = all(
            other["cons"]["p_two_sided"] <= 0.05 / (len(main_pairs) - k)
            for k, other in enumerate(main_pairs[:rank_idx + 1])
        )

    return {"clip_quantile": clip, "drivers": driver_summaries, "teammates": teammate_pairs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Path to slipstreamflow_val_predictions_2024.npz")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    table = residuals(args.predictions)
    report = {
        "status": "exploratory; 2024 validation only; not part of the pre-registered analysis",
        "units": "metres of 8 s progress, real minus forecast median, centred on the field (same race and role)",
        "windows": int(len(table)),
        "battles": int(table["battle"].nunique()),
        "races": int(table["race"].nunique()),
        "bootstrap": f"battle-level Poisson, {N_BOOT} replicates, seed 0",
        "raw": analyse(table, 0.0),
        "clipped": analyse(table, 0.02),
    }

    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)

    for variant in ("raw", "clipped"):
        print(variant)
        for pair in report[variant]["teammates"]:
            c = pair["cons"]
            print(
                f"  {pair['team']:16s} {pair['a']}-{pair['b']} races {pair['races']:2d}  "
                f"{c['est']:+.2f} m [{c['lo']:+.2f}, {c['hi']:+.2f}]  "
                f"p {c['p_two_sided']:.3f}  agree {pair['families_agree']}  "
                f"holm {pair.get('holm_reject_5pct', '-')}"
            )


if __name__ == "__main__":
    main()
