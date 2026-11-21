"""Does the Regime-A 'information floor' come from measurement noise (state estimation)?"""
import json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
def job(args):
    (pace_sd, ou_sd, use_prev), rep = args
    noise = 1.5
    import torch; torch.set_num_threads(1)
    import src.arena.forecast_test as FT
    from scripts.run_stage3_arena_eval import TorchMLPGauss
    from src.arena.sim import ArenaCfg, simulate, arena_windows
    cal = json.load(open(sys.argv[1]))
    v = np.asarray(cal["v_env"])
    base = dict(regime="A", pace_sd=pace_sd, ou_sd=ou_sd, ou_tau=cal["ou_tau"], brake_shift_sd=cal["brake_shift_sd"], pos_noise=noise)
    tr = arena_windows(simulate(v, 300, ArenaCfg(**base, laps=3.2, seed=1000 + rep)))
    te = arena_windows(simulate(v, 150, ArenaCfg(**base, laps=3.2, seed=5000 + rep)))
    FT.RidgeGauss = TorchMLPGauss
    FT.USE_PREV = use_prev
    keep = lambda W: {k: (v[W["has_prev"]] if isinstance(v, np.ndarray) and len(v) == len(W["has_prev"]) else v) for k, v in W.items()}
    tr, te = keep(tr), keep(te)
    out = {"noise": (pace_sd, ou_sd, use_prev), "rep": rep}
    for ego, nm in ((0, "F2L"), (1, "L2F")):
        r = FT.refit_placebo_test(tr, te, ego, float(len(v)), M=4, seed=rep)
        out[nm] = (r["gain_vs_refit_placebo"], r["p_vs_refit_placebo"])
    return out
if __name__ == "__main__":
    cal0 = json.load(open(sys.argv[1]))
    combos = [(cal0["pace_sd"], 0.0, False), (cal0["pace_sd"], 0.0, True), (cal0["pace_sd"], cal0["ou_sd"], False), (cal0["pace_sd"], cal0["ou_sd"], True)]
    jobs = [(c, r) for c in combos for r in range(6)]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(job, jobs))
    for n in combos:
        rs = [x for x in res if x["noise"] == n]
        f = np.array([x["F2L"] for x in rs]); l = np.array([x["L2F"] for x in rs])
        print(f"pace_sd={n[0]:.4f} ou_sd={n[1]:.3f} self_preview={n[2]!s:5}  F2L gain={100*f[:,0].mean():+.2f}% reject={np.mean(f[:,1]<0.05):.2f} | L2F gain={100*l[:,0].mean():+.2f}% reject={np.mean(l[:,1]<0.05):.2f}")
