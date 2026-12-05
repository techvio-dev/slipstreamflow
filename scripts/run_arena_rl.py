"""Issue #23 (Track 2B, tiers 1-2): offline RL in the braking-and-gap corridor game. Simulator only.

Stages
  check  payoff table of scripted attackers against scripted defenders; the game is usable only if
         the best attacker differs by defender (paired episodes)
  run    log data from the five behaviour policies, train per seed: flow behaviour cloning,
         tier 1 (rerank K flow samples by the behaviour policy's Q) and tier 2 (IQL critic, then a
         one-step policy distilled from the flow with a Q term), and evaluate every attacker against
         the behaviour pool, a held-out reactive defender, and an unseen pass rule

usage: python -m scripts.run_arena_rl --stage check --out DIR
       python -m scripts.run_arena_rl --stage run --seeds 5 --out DIR
Writes aggregate JSON only (no trajectories).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.rl import game as G

ALPHAS = (0.1, 0.3, 1.0, 3.0)
EVAL_SEED = 90001   # reported episodes
VAL_SEED = 70001    # alpha selection only: pool defenders, training rule, never reported as a result


def stage_check(out: Path, n: int):
    tr = G.load_track()
    att = [G.Scripted(f"margin{m:+.2f}_dive{d:.2f}", margin=m, dive=d, noise=0.05)
           for m in (0.0, 0.03, 0.05, 0.07) for d in (0.0, 0.03, 0.06)]
    dfd = [G.Scripted("slow", margin=0.0, noise=0.05), G.Scripted("mid", margin=0.03, noise=0.05),
           G.Scripted("fast", margin=0.05, noise=0.05), G.HELD_OUT]
    P = np.array([[G.play(tr, a, d, n, 11)["payoff_m"] for d in dfd] for a in att])
    M = P.mean(2)
    best = M.argmax(0)
    res = {"attackers": [a.name for a in att], "defenders": [d.name for d in dfd], "n_episodes": n,
           "mean_payoff_m": M.round(2).tolist(), "best_attacker_per_defender": [att[i].name for i in best], "pairs": []}
    for j in range(len(dfd)):
        for k in range(len(dfd)):
            if j != k and best[j] != best[k]:
                d = P[best[j], j] - P[best[k], j]
                res["pairs"].append({"against": dfd[j].name, "best": att[best[j]].name,
                                     "compared_with_best_against": dfd[k].name, "that_attacker": att[best[k]].name,
                                     "advantage_m": float(d.mean()), "se": float(d.std() / np.sqrt(n))})
    (out / "best_response_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("best_attacker_per_defender", "pairs")}, indent=1))


def make_data(tr, n_per_pair: int, device):
    import torch
    parts = {k: [] for k in ("obs", "act", "rew", "next_obs", "next_act", "done")}
    stats = {}
    for i, ego in enumerate(G.POOL):
        pay = []
        for j, opp in enumerate(G.POOL):
            r = G.play(tr, ego, opp, n_per_pair, 1000 + 10 * i + j, log=True)
            L = r["log"]
            obs, act, rew = L["obs"], L["act"], L["rew"]                     # (n, T, d), (n, T), (n, T)
            nxt = np.concatenate([obs[:, 1:], L["final_obs"][:, None]], 1)
            nact = np.concatenate([act[:, 1:], np.zeros_like(act[:, :1])], 1)
            done = np.zeros_like(rew); done[:, -1] = 1.0
            for k, v in (("obs", obs), ("act", act), ("rew", rew), ("next_obs", nxt), ("next_act", nact), ("done", done)):
                parts[k].append(v.reshape(-1, v.shape[-1]) if v.ndim == 3 else v.reshape(-1, 1))
            pay.append(float(r["payoff_m"].mean()))
        stats[ego.name] = float(np.mean(pay))
    data = {k: torch.as_tensor(np.concatenate(v), dtype=torch.float32, device=device) for k, v in parts.items()}
    return data, stats


def evaluate(tr, attackers: dict, n: int) -> dict:
    """Per attacker: per-episode payoffs against each defender under both rules (paired by game seed)."""
    defenders = G.POOL + [G.HELD_OUT]
    out = {}
    for name, att in attackers.items():
        rec = {}
        for rule_name, rule in (("train_rule", G.TRAIN_RULE), ("unseen_rule", G.UNSEEN_RULE)):
            for j, d in enumerate(defenders):
                r = G.play(tr, att, d, n, EVAL_SEED + j, rule)
                rec[(rule_name, d.name)] = {k: r[k].astype(float) for k in ("payoff_m", "ahead", "overshoot", "passes")}
        out[name] = rec
    return out


def validation_pool_payoff(tr, att, n: int) -> float:
    """Mean payoff against the pool defenders on the validation game seeds (training rule)."""
    return float(np.mean([G.play(tr, att, d, n, VAL_SEED + j, G.TRAIN_RULE)["payoff_m"].mean()
                          for j, d in enumerate(G.POOL)]))


def summarise(rec: dict) -> dict:
    pool = [d.name for d in G.POOL]
    s = {}
    for rule in ("train_rule", "unseen_rule"):
        pool_pay = np.mean([rec[(rule, d)]["payoff_m"] for d in pool], 0)      # per-episode mean over pool defenders
        s[rule] = {"pool_payoff_m": float(pool_pay.mean()),
                   "pool_win_rate": float(np.mean([rec[(rule, d)]["ahead"].mean() for d in pool])),
                   "pool_overshoots_per_episode": float(np.mean([rec[(rule, d)]["overshoot"].mean() for d in pool])),
                   "pool_passes_per_episode": float(np.mean([rec[(rule, d)]["passes"].mean() for d in pool])),
                   "held_out_payoff_m": float(rec[(rule, G.HELD_OUT.name)]["payoff_m"].mean()),
                   "held_out_win_rate": float(rec[(rule, G.HELD_OUT.name)]["ahead"].mean()),
                   "by_defender_payoff_m": {d: float(rec[(rule, d)]["payoff_m"].mean()) for d in pool + [G.HELD_OUT.name]}}
    return s


def paired(rec_a: dict, rec_b: dict, rule: str) -> dict:
    """Paired per-episode difference a - b: pool mean and held-out, with episode-level standard errors."""
    pool = [d.name for d in G.POOL]
    dp = np.mean([rec_a[(rule, d)]["payoff_m"] - rec_b[(rule, d)]["payoff_m"] for d in pool], 0)
    dh = rec_a[(rule, G.HELD_OUT.name)]["payoff_m"] - rec_b[(rule, G.HELD_OUT.name)]["payoff_m"]
    return {"pool_diff_m": float(dp.mean()), "pool_se": float(dp.std() / np.sqrt(len(dp))),
            "held_out_diff_m": float(dh.mean()), "held_out_se": float(dh.std() / np.sqrt(len(dh)))}


def across_seeds(vals: list[float]) -> dict:
    from scipy import stats
    v = np.asarray(vals, float)
    half = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    return {"mean": float(v.mean()), "ci95": [float(v.mean() - half), float(v.mean() + half)], "per_seed": v.round(2).tolist()}


def stage_run(out: Path, a):
    import torch
    from src.rl import agents as A
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = G.load_track()
    t0 = time.time()
    data, beh_stats = make_data(tr, a.n_per_pair, dev)
    res = {"config": {"n_per_pair": a.n_per_pair, "transitions": int(data["obs"].shape[0]), "eval_episodes": a.n_eval,
                      "seeds": a.seeds, "K": a.K, "alphas": list(ALPHAS), "eval_seed": EVAL_SEED, "val_seed": VAL_SEED, "gamma": A.GAMMA, "expectile": a.expectile,
                      "steps": {"bc": a.bc_steps, "critic": a.q_steps, "one_step": a.pi_steps},
                      "game": {"scrub": G.SCRUB, "lock_s": G.LOCK_S, "tol": G.TOL, "tow": G.TOW, "dirty": G.DIRTY,
                               "win_bonus_m": G.WIN_BONUS_M, "train_rule": vars(G.TRAIN_RULE) | {},
                               "unseen_rule": {"dv_zone": G.UNSEEN_RULE.dv_zone, "dv_straight": G.UNSEEN_RULE.dv_straight}}},
           "behaviour_payoff_in_data_m": beh_stats}
    res["config"]["game"]["train_rule"] = {"dv_zone": G.TRAIN_RULE.dv_zone, "dv_straight": None}
    print(f"data {data['obs'].shape[0]} transitions in {time.time() - t0:.0f}s", flush=True)
    scripted = evaluate(tr, {p.name: p for p in G.POOL}, a.n_eval)
    res["scripted"] = {k: summarise(v) for k, v in scripted.items()}
    best_name = max(res["scripted"], key=lambda k: res["scripted"][k]["train_rule"]["pool_payoff_m"])
    res["best_scripted_on_pool"] = best_name
    learned, per_seed, alpha_selection = {}, [], []
    for seed in range(a.seeds):
        t = time.time()
        bc = A.train_bc(data, a.bc_steps, seed, dev)
        qb = A.train_sarsa_q(data, a.q_steps, seed, dev)
        qi, _ = A.train_iql(data, a.q_steps, seed, dev, expectile=a.expectile)
        att = {"bc": A.Learned("bc", "bc", dev, bc=bc, seed=seed),
               "tier1_rerank_behaviour_q": A.Learned("t1", "rerank", dev, bc=bc, q=qb, K=a.K, seed=seed),
               "tier2_rerank_iql_q": A.Learned("t2r", "rerank", dev, bc=bc, q=qi, K=a.K, seed=seed)}
        mus = {}
        for al in ALPHAS:
            mus[al] = A.train_one_step(data, bc, qi, al, a.pi_steps, seed, dev)
            att[f"tier2_one_step_alpha{al:g}"] = A.Learned("t2", "one_step", dev, mu=mus[al], seed=seed)
        # separate policy objects, so validation rollouts do not advance the reported policies' sampler
        val = {al: validation_pool_payoff(tr, A.Learned("t2v", "one_step", dev, mu=mus[al], seed=seed), a.n_eval)
               for al in ALPHAS}
        chosen = max(val, key=val.get)
        alpha_selection.append({"seed": seed, "validation_pool_payoff_m": {f"{k:g}": round(v, 2) for k, v in val.items()},
                                "chosen_alpha": chosen})
        rec = evaluate(tr, att, a.n_eval)
        rec["tier2_one_step_selected"] = rec[f"tier2_one_step_alpha{chosen:g}"]   # same episodes, no re-roll
        row = {"seed": seed}
        for name, r in rec.items():
            row[name] = {"summary": summarise(r),
                         "vs_bc": {rule: paired(r, rec["bc"], rule) for rule in ("train_rule", "unseen_rule")},
                         "vs_best_scripted": {rule: paired(r, scripted[best_name], rule) for rule in ("train_rule", "unseen_rule")}}
        per_seed.append(row)
        print(json.dumps({"seed": seed, "wall_s": round(time.time() - t), **{
            n: [round(row[n]["summary"]["train_rule"]["pool_payoff_m"], 1), round(row[n]["summary"]["train_rule"]["held_out_payoff_m"], 1)]
            for n in rec}}), flush=True)
        learned = rec
    names = [k for k in per_seed[0] if k != "seed"]
    agg = {}
    for n in names:
        agg[n] = {}
        for rule in ("train_rule", "unseen_rule"):
            agg[n][rule] = {
                "pool_payoff_m": across_seeds([r[n]["summary"][rule]["pool_payoff_m"] for r in per_seed]),
                "held_out_payoff_m": across_seeds([r[n]["summary"][rule]["held_out_payoff_m"] for r in per_seed]),
                "pool_win_rate": across_seeds([r[n]["summary"][rule]["pool_win_rate"] for r in per_seed]),
                "held_out_win_rate": across_seeds([r[n]["summary"][rule]["held_out_win_rate"] for r in per_seed]),
                "pool_overshoots_per_episode": across_seeds([r[n]["summary"][rule]["pool_overshoots_per_episode"] for r in per_seed]),
                "pool_passes_per_episode": across_seeds([r[n]["summary"][rule]["pool_passes_per_episode"] for r in per_seed]),
                "vs_bc_pool_m": across_seeds([r[n]["vs_bc"][rule]["pool_diff_m"] for r in per_seed]),
                "vs_bc_held_out_m": across_seeds([r[n]["vs_bc"][rule]["held_out_diff_m"] for r in per_seed]),
                "vs_best_scripted_pool_m": across_seeds([r[n]["vs_best_scripted"][rule]["pool_diff_m"] for r in per_seed]),
                "vs_best_scripted_held_out_m": across_seeds([r[n]["vs_best_scripted"][rule]["held_out_diff_m"] for r in per_seed]),
                "by_defender_payoff_m": {d: float(np.mean([r[n]["summary"][rule]["by_defender_payoff_m"][d] for r in per_seed]))
                                         for d in per_seed[0][n]["summary"][rule]["by_defender_payoff_m"]}}
    res["learned"] = agg
    res["alpha_selection"] = {"rule": "per training seed, best mean payoff against the pool defenders on validation game seeds "
                                       f"{VAL_SEED}+j (training rule); results are reported on {EVAL_SEED}+j",
                              "per_seed": alpha_selection}
    res["episode_level_se_example_seed0"] = {n: per_seed[0][n]["vs_bc"]["train_rule"] for n in names}
    res["wall_s"] = round(time.time() - t0)
    (out / "arena_rl_results.json").write_text(json.dumps(res, indent=1))
    print("written", out / "arena_rl_results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "run"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_check", type=int, default=6000)
    ap.add_argument("--n_per_pair", type=int, default=400)
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--expectile", type=float, default=0.9)
    ap.add_argument("--bc_steps", type=int, default=20000)
    ap.add_argument("--q_steps", type=int, default=40000)
    ap.add_argument("--pi_steps", type=int, default=20000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stage_check(out, a.n_check) if a.stage == "check" else stage_run(out, a)
