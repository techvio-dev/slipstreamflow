"""STAGE 3 - frozen evaluator checks + calibrated 3-regime arena (A/B/C) with power curves.

1. runs the frozen-evaluator unit tests (tests/test_metrics.py) and records the result;
2. calibrates the arena on a 2023 TRAINING race grid (free-air envelope, pace spread, noise,
   braking-point variability);
3. for each regime/coupling setting and replication, simulates train/test episode sets, fits the
   restricted (summary-only) and unrestricted (actual-rival) forecasters, and records the
   directional gain and one-sided cluster p-values (vs retrained summary and vs CPT placebo).
   Forecasters: ridge+kinematic extrapolator (CPU) and a GPU MLP (flexible).
usage: python -m scripts.run_stage3_arena_eval --forecaster ridge|mlp --reps 8 [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.config import ART, PILOT_EVENTS

OUT = ART / "stage3_arena"
OUT.mkdir(parents=True, exist_ok=True)

SETTINGS = [("A", {}), ("B_LF", {"gamma_LF": 1.0}), ("B_LF", {"gamma_LF": 2.0}), ("B_LF", {"gamma_LF": 4.0}),
            ("B_FL", {"gamma_FL": 1.0}), ("B_FL", {"gamma_FL": 2.0}), ("B_FL", {"gamma_FL": 4.0}),
            ("C1", {}), ("C2", {})]


class TorchMLPGauss:
    """Flexible forecaster: MLP mean (GPU) + Gaussian residual covariance from a held-out 20%."""

    def __init__(self, hidden=256, epochs=40, lr=1e-3, seed=0):
        self.hidden, self.epochs, self.lr, self.seed = hidden, epochs, lr, seed

    def fit(self, X, Y, groups, seed=0):
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rng = np.random.default_rng(seed)
        ug = np.unique(groups)
        hold = set(rng.choice(ug, max(1, len(ug) // 5), replace=False))
        te = np.array([g in hold for g in groups])
        self.mu, self.sd = X[~te].mean(0), X[~te].std(0) + 1e-6
        self.ym, self.ys = Y[~te].mean(0), Y[~te].std(0) + 1e-6
        torch.manual_seed(seed)
        d = X.shape[1]
        net = torch.nn.Sequential(torch.nn.Linear(d, self.hidden), torch.nn.GELU(), torch.nn.Linear(self.hidden, self.hidden),
                                  torch.nn.GELU(), torch.nn.Linear(self.hidden, Y.shape[1])).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        Xt = torch.as_tensor((X[~te] - self.mu) / self.sd, dtype=torch.float32, device=dev)
        Yt = torch.as_tensor((Y[~te] - self.ym) / self.ys, dtype=torch.float32, device=dev)
        Xv = torch.as_tensor((X[te] - self.mu) / self.sd, dtype=torch.float32, device=dev)
        Yv = torch.as_tensor((Y[te] - self.ym) / self.ys, dtype=torch.float32, device=dev)
        best, best_state, bs = np.inf, None, 512
        for ep in range(self.epochs):
            perm = torch.randperm(len(Xt), device=dev)
            net.train()
            for i in range(0, len(Xt), bs):
                j = perm[i:i + bs]
                loss = ((net(Xt[j]) - Yt[j]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(((net(Xv) - Yv) ** 2).mean())
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net, self.dev = net, dev
        with torch.no_grad():
            R = Y[te] - (net(Xv).cpu().numpy() * self.ys + self.ym)
        self.C = np.linalg.cholesky(np.cov(R.T) + 1e-6 * np.eye(Y.shape[1]))
        return self

    def sample(self, X, K=20, seed=0):
        import torch
        with torch.no_grad():
            m = self.net(torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.dev)).cpu().numpy()
        m = m * self.ys + self.ym
        eps = np.random.default_rng(seed).standard_normal((len(X), K, m.shape[1])) @ self.C.T
        return m[:, None, :] + eps


def run_one(job: dict) -> dict:
    import torch
    torch.set_num_threads(int(job.get("threads", 1)))
    import src.arena.forecast_test as FT
    from src.arena.sim import ArenaCfg, arena_windows, simulate
    cal = job["cal"]
    v_env = np.asarray(cal["v_env"])
    regime = job["regime"].split("_")[0]
    base = dict(pace_sd=cal["pace_sd"], ou_sd=cal["ou_sd"], ou_tau=cal["ou_tau"],
                brake_shift_sd=cal["brake_shift_sd"], pos_noise=1.5)
    cfg = ArenaCfg(regime=regime, laps=3.2, **base, **job["kw"])
    t = time.time()
    keep = lambda W: {k: (v[W["has_prev"]] if isinstance(v, np.ndarray) and len(v) == len(W["has_prev"]) else v)  # noqa: E731
                      for k, v in W.items()}
    tr = keep(arena_windows(simulate(v_env, job["n_train"], ArenaCfg(**{**cfg.__dict__, "seed": 1000 + job["rep"]}))))
    te = keep(arena_windows(simulate(v_env, job["n_test"], ArenaCfg(**{**cfg.__dict__, "seed": 5000 + job["rep"]}))))
    FT.USE_PREV = True                         # same restricted information as the real pipeline
    if job["forecaster"] == "mlp":
        FT.RidgeGauss = TorchMLPGauss          # swap the model class used inside full_test
    res = {"regime": job["regime"], "kw": job["kw"], "rep": job["rep"], "forecaster": job["forecaster"],
           "n_train_windows": int(len(tr["k0"])), "n_test_windows": int(len(te["k0"]))}
    for ego, name in ((0, "F2L"), (1, "L2F")):
        res[name] = FT.full_test(tr, te, ego, float(len(v_env)), K=20, M=10, seed=job["rep"])
        if job.get("refit", False):
            res[name].update(FT.refit_placebo_test(tr, te, ego, float(len(v_env)), K=20, M=4, seed=job["rep"]))
    res["wall_s"] = round(time.time() - t, 1)
    return res


def calibrate() -> dict:
    from src.arena.calibrate import calibrate_from_grid
    from src.data.race_grid import build_race_grid
    ev = [e for e in PILOT_EVENTS if e.split == "train" and "Bahrain" in e.gp][0]
    cal = calibrate_from_grid(build_race_grid(ev, "fused"))
    cal["race"] = ev.race_id
    return cal


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecaster", default="ridge", choices=["ridge", "mlp"])
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=150)
    ap.add_argument("--skip_tests", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--refit", action="store_true", help="also run the refit-placebo CRT")
    ap.add_argument("--tag", default="")
    ap.add_argument("--settings", default="", help="subset, e.g. A,B_FL:4,B_LF:4,C2")
    a = ap.parse_args()
    t_all = time.time()
    rep = {}
    if not a.skip_tests:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_metrics.py"], capture_output=True, text=True)
        rep["evaluator_unit_tests"] = r.stdout.strip().splitlines()[-1] if (r.stdout and r.stdout.strip()) else r.stderr[-300:]
    calp = OUT / "arena_calibration.json"
    if calp.exists():
        cal = json.loads(calp.read_text())
    else:
        cal = calibrate()
        calp.write_text(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cal.items()}))
    rep["calibration"] = {k: v for k, v in cal.items() if k != "v_env"}
    if a.settings:
        sub = []
        for tok in a.settings.split(","):
            r, _, g = tok.partition(":")
            kw = {} if not g else {("gamma_FL" if r == "B_FL" else "gamma_LF"): float(g)}
            sub.append((r, kw))
        SETTINGS = sub
    jobs = [{"regime": r, "kw": kw, "rep": i, "forecaster": a.forecaster, "n_train": a.n_train, "n_test": a.n_test,
             "threads": a.threads, "refit": a.refit,
             "cal": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cal.items()}}
            for r, kw in SETTINGS for i in range(a.reps)]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(run_one, jobs))
    rep["results"] = results
    # rejection rates per setting / direction / contrast at alpha = 0.05
    summ = {}
    for r, kw in SETTINGS:
        key = f"{r}{'' if not kw else '_' + '_'.join(f'{k}={v}' for k, v in kw.items())}"
        rs = [x for x in results if x["regime"] == r and x["kw"] == kw]
        summ[key] = {d: {"reject_vs_summary": float(np.mean([x[d]["p_vs_summary"] < 0.05 for x in rs])),
                         "reject_vs_placebo": float(np.mean([x[d]["p_vs_placebo"] < 0.05 for x in rs])),
                         "mean_gain_vs_summary_pct": 100 * float(np.mean([x[d]["gain_vs_summary"] for x in rs])),
                         "mean_gain_vs_placebo_pct": 100 * float(np.mean([x[d]["gain_vs_placebo"] for x in rs])),
                         **({"reject_vs_refit_placebo": float(np.mean([x[d]["p_vs_refit_placebo"] < 0.05 for x in rs])),
                             "mean_gain_vs_refit_placebo_pct": 100 * float(np.mean([x[d]["gain_vs_refit_placebo"] for x in rs]))}
                            if "p_vs_refit_placebo" in rs[0][d] else {})}
                     for d in ("F2L", "L2F")}
    rep["rejection_rates"] = summ
    rep["wall_s"] = round(time.time() - t_all, 1)
    (OUT / f"arena_power_{a.forecaster}{a.tag}.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(summ, indent=1))
