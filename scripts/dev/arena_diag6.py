import numpy as np, time
from sklearn.neural_network import MLPRegressor
from src.arena.sim import ArenaCfg, simulate, arena_windows
import src.arena.forecast_test as FT
from src.eval.metrics import energy_score, cluster_signflip_pvalue
s = np.arange(4000.0); v = np.full_like(s, 85.0)
for c, vmin in ((900, 25), (2100, 40), (3300, 30)):
    b = (s > c - 160) & (s <= c); v[b] = np.minimum(v[b], vmin + (85 - vmin) * (c - s[b]) / 160)
    x = (s > c) & (s < c + 500); v[x] = np.minimum(v[x], vmin + (85 - vmin) * ((s[x] - c) / 500) ** 0.7)
FT.USE_KIN = True
class MLPGauss(FT.RidgeGauss):
    def fit(self, X, Y, groups, seed=0):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        mk = lambda: MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-4, learning_rate_init=1e-3, max_iter=60, early_stopping=True, random_state=seed)
        self.net = mk().fit(Z, (Y - self.ym) / self.ys)
        ug = np.unique(groups); rng = np.random.default_rng(seed); fold = dict(zip(ug, rng.integers(0, 2, len(ug))))
        f = np.array([fold[g] for g in groups]); R = np.zeros_like(Y)
        for k in (0, 1):
            n = mk().fit(Z[f != k], (Y[f != k] - self.ym) / self.ys)
            R[f == k] = Y[f == k] - (n.predict(Z[f == k]) * self.ys + self.ym)
        self.C = np.linalg.cholesky(np.cov(R.T) + 1e-6 * np.eye(Y.shape[1])); return self
    def sample(self, X, K=20, seed=0):
        m = self.net.predict((X - self.mu) / self.sd) * self.ys + self.ym
        eps = np.random.default_rng(seed).standard_normal((len(X), K, m.shape[1])) @ self.C.T
        return m[:, None, :] + eps
def test(Mdl, tr, te, ego):
    Ytr, Yte = tr["fut"][:, ego], te["fut"][:, ego]; sc = Ytr.std(0) + 1e-6
    es = {}
    for nm, use in (("s", False), ("a", True)):
        m = Mdl().fit(FT.design(tr, ego, use), Ytr, tr["episode"])
        es[nm] = energy_score(m.sample(FT.design(te, ego, use), 20, 1), Yte, scale=sc)
    g = (es["s"] - es["a"]).mean(); p = cluster_signflip_pvalue(es["s"], es["a"], te["episode"], n_perm=2000)
    return g / es["s"].mean(), (p / 2 if g > 0 else 1 - p / 2), es["s"].mean()
for ntr, label in ((300, "300 train episodes"), (1200, "1200 train episodes")):
    tr = arena_windows(simulate(v, ntr, ArenaCfg(regime="A", seed=1)))
    te = arena_windows(simulate(v, 150, ArenaCfg(regime="A", seed=2)))
    for Mdl, nm in ((FT.RidgeGauss, "ridge"), (MLPGauss, "mlp")):
        t = time.time()
        r0, r1 = test(Mdl, tr, te, 0), test(Mdl, tr, te, 1)
        print(f"A realistic {label:20s} {nm:5s} ES_sum={r0[2]:.4f} F->L gain={r0[0]*100:+.2f}% p={r0[1]:.3f} | L->F gain={r1[0]*100:+.2f}% p={r1[1]:.3f} ({time.time()-t:.0f}s)", flush=True)
