"""Offline RL in the braking-and-gap corridor simulator (Report Section 8 extension).

Two stages:
  * ``check``  Sanity-check the scripted payoff matrix to verify that the best
               attacker varies across defenders.
  * ``run``    Collect offline transitions from the five behaviour policies
               (10,000 episodes total), train FlowBC, Tier 1 (behaviour-Q
               reranking), and Tier 2 (IQL critic + one-step distilled policy
               with validation-selected ``alpha``), and evaluate across 5 seeds
               against the behaviour pool, held-out reactive defender, and an
               unseen passing rule.

Usage:
    python -m scripts.run_rl --stage check --out artifacts/experiments/arena_rl
    python -m scripts.run_rl --stage run --seeds 5 --out artifacts/experiments/arena_rl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from src.rl import game as G


ALPHAS = (0.1, 0.3, 1.0, 3.0)
EVAL_SEED = 90001   # reported evaluation episodes
VAL_SEED = 70001    # validation seed for selecting alpha (never reported)


def stage_check(out_dir: Path, n_episodes: int) -> None:
    """Compute scripted attacker-vs-defender payoff matrix to verify strategic richness."""
    track = G.load_track()
    attackers = [
        G.Scripted(f"margin{m:+.2f}_dive{d:.2f}", margin=m, dive=d, noise=0.05)
        for m in (0.0, 0.03, 0.05, 0.07)
        for d in (0.0, 0.03, 0.06)
    ]
    defenders = [
        G.Scripted("slow", margin=0.0, noise=0.05),
        G.Scripted("mid", margin=0.03, noise=0.05),
        G.Scripted("fast", margin=0.05, noise=0.05),
        G.HELD_OUT,
    ]

    payoffs = np.array([[G.play(track, att, dfd, n_episodes, 11)["payoff_m"] for dfd in defenders] for att in attackers])
    mean_mat = payoffs.mean(axis=2)
    best_idx = mean_mat.argmax(axis=0)

    pairs = []
    for j in range(len(defenders)):
        for k in range(len(defenders)):
            if j != k and best_idx[j] != best_idx[k]:
                diff = payoffs[best_idx[j], j] - payoffs[best_idx[k], j]
                pairs.append({
                    "against": defenders[j].name,
                    "best": attackers[best_idx[j]].name,
                    "compared_with_best_against": defenders[k].name,
                    "that_attacker": attackers[best_idx[k]].name,
                    "advantage_m": float(diff.mean()),
                    "se": float(diff.std() / np.sqrt(n_episodes)),
                })

    result = {
        "attackers": [a.name for a in attackers],
        "defenders": [d.name for d in defenders],
        "n_episodes": n_episodes,
        "mean_payoff_m": mean_mat.round(2).tolist(),
        "best_attacker_per_defender": [attackers[i].name for i in best_idx],
        "pairs": pairs,
    }
    (out_dir / "best_response_check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("best_attacker_per_defender", "pairs")}, indent=1))


def collect_offline_data(track: dict, n_per_pair: int, device):
    """Log transitions across all 5 x 5 scripted behaviour policy match-ups."""
    import torch

    buffers: dict[str, list[np.ndarray]] = {k: [] for k in ("obs", "act", "rew", "next_obs", "next_act", "done")}
    behaviour_stats = {}

    for i, ego in enumerate(G.POOL):
        pair_payoffs = []
        for j, opp in enumerate(G.POOL):
            rollout = G.play(track, ego, opp, n_per_pair, 1000 + 10 * i + j, log=True)
            traj = rollout["log"]
            obs, act, rew = traj["obs"], traj["act"], traj["rew"]

            next_obs = np.concatenate([obs[:, 1:], traj["final_obs"][:, None]], axis=1)
            next_act = np.concatenate([act[:, 1:], np.zeros_like(act[:, :1])], axis=1)
            done = np.zeros_like(rew)
            done[:, -1] = 1.0

            for key, arr in (
                ("obs", obs), ("act", act), ("rew", rew),
                ("next_obs", next_obs), ("next_act", next_act), ("done", done),
            ):
                buffers[key].append(arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1))
            pair_payoffs.append(float(rollout["payoff_m"].mean()))

        behaviour_stats[ego.name] = float(np.mean(pair_payoffs))

    data = {k: torch.as_tensor(np.concatenate(v), dtype=torch.float32, device=device) for k, v in buffers.items()}
    return data, behaviour_stats


def evaluate_attackers(track: dict, attackers: dict, n_episodes: int) -> dict:
    """Evaluate every attacker against pool + held-out defenders under both passing rules."""
    defenders = G.POOL + [G.HELD_OUT]
    results = {}
    for name, att in attackers.items():
        rec = {}
        for rule_name, rule in (("train_rule", G.TRAIN_RULE), ("unseen_rule", G.UNSEEN_RULE)):
            for j, dfd in enumerate(defenders):
                r = G.play(track, att, dfd, n_episodes, EVAL_SEED + j, rule)
                rec[(rule_name, dfd.name)] = {k: r[k].astype(float) for k in ("payoff_m", "ahead", "overshoot", "passes")}
        results[name] = rec
    return results


def summarise_eval(rec: dict) -> dict:
    pool_names = [d.name for d in G.POOL]
    summary = {}
    for rule in ("train_rule", "unseen_rule"):
        pool_pay = np.mean([rec[(rule, d)]["payoff_m"] for d in pool_names], axis=0)
        summary[rule] = {
            "pool_payoff_m": float(pool_pay.mean()),
            "pool_win_rate": float(np.mean([rec[(rule, d)]["ahead"].mean() for d in pool_names])),
            "pool_overshoots_per_episode": float(np.mean([rec[(rule, d)]["overshoot"].mean() for d in pool_names])),
            "pool_passes_per_episode": float(np.mean([rec[(rule, d)]["passes"].mean() for d in pool_names])),
            "held_out_payoff_m": float(rec[(rule, G.HELD_OUT.name)]["payoff_m"].mean()),
            "held_out_win_rate": float(rec[(rule, G.HELD_OUT.name)]["ahead"].mean()),
            "by_defender_payoff_m": {d: float(rec[(rule, d)]["payoff_m"].mean()) for d in pool_names + [G.HELD_OUT.name]},
        }
    return summary


def paired_diff(rec_a: dict, rec_b: dict, rule: str) -> dict:
    pool_names = [d.name for d in G.POOL]
    dp = np.mean([rec_a[(rule, d)]["payoff_m"] - rec_b[(rule, d)]["payoff_m"] for d in pool_names], axis=0)
    dh = rec_a[(rule, G.HELD_OUT.name)]["payoff_m"] - rec_b[(rule, G.HELD_OUT.name)]["payoff_m"]
    return {
        "pool_diff_m": float(dp.mean()),
        "pool_se": float(dp.std() / np.sqrt(len(dp))),
        "held_out_diff_m": float(dh.mean()),
        "held_out_se": float(dh.std() / np.sqrt(len(dh))),
    }


def across_seeds(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    half = float(stats.t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else float("nan")
    return {"mean": float(arr.mean()), "ci95": [float(arr.mean() - half), float(arr.mean() + half)], "per_seed": arr.round(2).tolist()}


def stage_run(out_dir: Path, args) -> None:
    """Train offline RL policies across ``args.seeds`` seeds and save aggregate results."""
    import torch
    from src.rl import agents as A

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    track = G.load_track()
    t_start = time.time()

    data, beh_stats = collect_offline_data(track, args.n_per_pair, device)
    print(f"Collected {data['obs'].shape[0]} offline transitions in {time.time() - t_start:.0f}s", flush=True)

    scripted = evaluate_attackers(track, {p.name: p for p in G.POOL}, args.n_eval)
    scripted_summary = {k: summarise_eval(v) for k, v in scripted.items()}
    best_scripted = max(scripted_summary, key=lambda k: scripted_summary[k]["train_rule"]["pool_payoff_m"])

    per_seed = []
    alpha_selection = []

    for seed in range(args.seeds):
        t_seed = time.time()
        bc = A.train_bc(data, args.bc_steps, seed, device)
        q_beh = A.train_sarsa_q(data, args.q_steps, seed, device)
        q_iql, _ = A.train_iql(data, args.q_steps, seed, device, expectile=args.expectile)

        attackers = {
            "bc": A.Learned("bc", "bc", device, bc=bc, seed=seed),
            "tier1_rerank_behaviour_q": A.Learned("t1", "rerank", device, bc=bc, q=q_beh, K=args.K, seed=seed),
            "tier2_rerank_iql_q": A.Learned("t2r", "rerank", device, bc=bc, q=q_iql, K=args.K, seed=seed),
        }

        one_step_models = {}
        for alpha in ALPHAS:
            one_step_models[alpha] = A.train_one_step(data, bc, q_iql, alpha, args.pi_steps, seed, device)
            attackers[f"tier2_one_step_alpha{alpha:g}"] = A.Learned("t2", "one_step", device, mu=one_step_models[alpha], seed=seed)

        # Select distillation weight alpha strictly on separate validation seeds.
        val_payoffs = {
            alpha: float(
                np.mean([
                    G.play(track, A.Learned("t2v", "one_step", device, mu=one_step_models[alpha], seed=seed), d, args.n_eval, VAL_SEED + j)["payoff_m"].mean()
                    for j, d in enumerate(G.POOL)
                ])
            )
            for alpha in ALPHAS
        }
        chosen_alpha = max(val_payoffs, key=val_payoffs.get)
        alpha_selection.append({
            "seed": seed,
            "validation_pool_payoff_m": {f"{k:g}": round(v, 2) for k, v in val_payoffs.items()},
            "chosen_alpha": chosen_alpha,
        })

        eval_rec = evaluate_attackers(track, attackers, args.n_eval)
        eval_rec["tier2_one_step_selected"] = eval_rec[f"tier2_one_step_alpha{chosen_alpha:g}"]

        seed_row = {"seed": seed}
        for name, r in eval_rec.items():
            seed_row[name] = {
                "summary": summarise_eval(r),
                "vs_bc": {rule: paired_diff(r, eval_rec["bc"], rule) for rule in ("train_rule", "unseen_rule")},
                "vs_best_scripted": {rule: paired_diff(r, scripted[best_scripted], rule) for rule in ("train_rule", "unseen_rule")},
            }
        per_seed.append(seed_row)
        print(f"seed {seed} done in {time.time() - t_seed:.0f}s (chosen alpha={chosen_alpha})", flush=True)

    policy_names = [k for k in per_seed[0] if k != "seed"]
    aggregated = {}
    for name in policy_names:
        aggregated[name] = {}
        for rule in ("train_rule", "unseen_rule"):
            aggregated[name][rule] = {
                "pool_payoff_m": across_seeds([r[name]["summary"][rule]["pool_payoff_m"] for r in per_seed]),
                "held_out_payoff_m": across_seeds([r[name]["summary"][rule]["held_out_payoff_m"] for r in per_seed]),
                "pool_win_rate": across_seeds([r[name]["summary"][rule]["pool_win_rate"] for r in per_seed]),
                "held_out_win_rate": across_seeds([r[name]["summary"][rule]["held_out_win_rate"] for r in per_seed]),
                "vs_bc_pool_m": across_seeds([r[name]["vs_bc"][rule]["pool_diff_m"] for r in per_seed]),
                "vs_bc_held_out_m": across_seeds([r[name]["vs_bc"][rule]["held_out_diff_m"] for r in per_seed]),
                "vs_best_scripted_pool_m": across_seeds([r[name]["vs_best_scripted"][rule]["pool_diff_m"] for r in per_seed]),
                "vs_best_scripted_held_out_m": across_seeds([r[name]["vs_best_scripted"][rule]["held_out_diff_m"] for r in per_seed]),
            }

    payload = {
        "behaviour_payoff_in_data_m": beh_stats,
        "scripted": scripted_summary,
        "best_scripted_on_pool": best_scripted,
        "learned": aggregated,
        "alpha_selection": {"per_seed": alpha_selection},
        "wall_s": round(time.time() - t_start),
    }
    (out_dir / "arena_rl_results.json").write_text(json.dumps(payload, indent=1))
    print("written", out_dir / "arena_rl_results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["check", "run"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_check", type=int, default=6000)
    parser.add_argument("--n_per_pair", type=int, default=400)
    parser.add_argument("--n_eval", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--expectile", type=float, default=0.9)
    parser.add_argument("--bc_steps", type=int, default=20000)
    parser.add_argument("--q_steps", type=int, default=40000)
    parser.add_argument("--pi_steps", type=int, default=20000)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_check(out_dir, args.n_check) if args.stage == "check" else stage_run(out_dir, args)


if __name__ == "__main__":
    main()
