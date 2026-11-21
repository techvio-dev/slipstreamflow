Create exactly two files in this repository and nothing else: `src/eval/metrics.py` and `tests/test_metrics.py`.
Do not modify any other file. Pure numpy/scipy (sklearn allowed only inside tests). Python 3.11, numpy 2.x.
This is a FROZEN EVALUATOR for probabilistic multi-step trajectory forecasts (Formula 1 duels). Correctness > speed, but
must handle N=1e5 windows, K<=100 samples, D<=120 dims via chunking (process N in chunks of 2048).

API (all functions vectorised over windows; return per-window arrays unless stated):
1. `energy_score(samples, y, scale=None, fair=True) -> (N,)`; samples (N,K,D), y (N,D); if scale (D,) given, divide both by it
   (train-fitted per-dimension std). fair=True: ES = mean_k||X_k-y|| - 1/(2K(K-1)) sum_{k!=l}||X_k-X_l|| ;
   fair=False uses 1/(2K^2) sum_{k,l}. Pairwise term via chunked broadcasting (no python loops over k).
2. `variogram_score(samples, y, p=0.5, weights=None, fair=True) -> (N,)`:
   VS = sum_{i<j} w_ij ( |y_i-y_j|^p - mean_k |X_ki-X_kj|^p )^2. fair=True subtracts the finite-K bias
   w_ij * var_k(|X_ki-X_kj|^p)/K (unbiased sample variance, ddof=1) so E[VS_fair] does not depend on K.
   `variogram_weights(T, n_series, max_lag=None, cross=True) -> (D,D)` for D=T*n_series laid out series-major
   ([series0 t1..tT, series1 t1..tT,...]): within-series pairs weight 1/|t_i-t_j| (0 beyond max_lag),
   cross-series pairs weight 1/(1+|t_i-t_j|) if cross else 0; zero diagonal.
3. `multiclass_log_loss(probs, y, eps=1e-6)` (mean scalar) and `brier_score(probs, y)` (mean over windows of
   sum_c (p_c - 1[y=c])^2) ; `probs_from_samples(class_samples, n_classes, prior=None, alpha=1.0) -> (N,C)`:
   class_samples (N,K) ints; Dirichlet smoothing p = (counts + alpha*prior)/(K+alpha), prior defaults to uniform.
   `base_rate(y, n_classes)`.
4. Generative diagnostics:
   - `wasserstein1(a, b)` 1-D W1 (scipy.stats.wasserstein_distance);
   - `js_divergence(a, b, edges)` Jensen-Shannon divergence (base 2, in [0,1]) between histograms on given bin edges
     (edges fitted on train by caller; add 1e-12 smoothing);
   - `braking_onsets(brk, dt)`: brk (N,T) binary; returns first 0->1 transition time per row (nan if none);
   - `onset_lag(brk_ego, brk_rival, dt)`: rival_onset - ego_onset per row;
   - `fit_motif_thresholds(dgap_train, q=(1/3, 2/3))` -> (lo, hi) quantiles of per-step gap change;
     `motif_frequencies(gap, lo, hi, order=2|3)`: discretise np.diff(gap,axis=1) into symbols C(<lo) H(else) E(>hi),
     return dict {motif_string: relative frequency} of n-grams over all rows (counts normalised to sum 1);
   - `sample_diversity(samples)`: mean pairwise L2 distance among the K samples per window (N,);
   - `nearest_train_distance(samples_or_futures, train_futures)`: min L2 distance to a train set via scipy cKDTree,
     input (N,D) or (N,K,D) (then per sample) -> same leading shape.
5. Inference helpers:
   - `paired_cluster_bootstrap(a, b, clusters, n_boot=2000, seed=0, alpha=0.05)` -> dict(mean_diff, lo, hi, n_clusters)
     for mean(a-b) resampling CLUSTERS with replacement (each cluster contributes its windows);
   - `cluster_signflip_pvalue(a, b, clusters, n_perm=10000, seed=0)` two-sided p-value: flip sign of cluster-summed
     differences (statistic = mean over windows of a-b);
   - `placebo_randomization_pvalue(score_actual, score_placebo, n_perm=10000, seed=0, groups=None)`:
     score_actual (N,), score_placebo (N,M). Lower score = better. Statistic T = mean_n(score_actual - mean_m placebo).
     Null: per duel (or per group if `groups` given: one shared draw per group) pick uniformly which of the M+1
     histories is "actual"; p = (1 + #{T_null <= T_obs}) / (1 + n_perm) (one-sided: actual better).
Every function gets a short docstring with the formula.

Tests (pytest, must pass with `python -m pytest -q tests/test_metrics.py` from repo root, total runtime < 60 s):
- ES fair vs brute-force python loops on small random arrays (both fair and non-fair); scale argument;
- ES propriety (Monte Carlo): forecasts sampled from the true N(0,I) beat shifted and over-dispersed forecasts on average;
- ES_fair expectation independent of K (K=5 vs K=100) within MC tolerance when forecast = truth distribution;
- VS vs brute force; VS_fair expectation independent of K (K=5 vs K=200) when forecast = truth; variogram_weights layout;
- log loss / brier vs sklearn.metrics.log_loss / manual brier; probs_from_samples never 0 and rows sum to 1;
- W1 vs scipy; JS: identical -> 0, symmetric, disjoint -> ~1;
- braking_onsets / onset_lag on hand-made arrays; motif_frequencies on a hand-made sequence (exact expected counts);
- sample_diversity & nearest_train_distance hand checks;
- cluster bootstrap CI contains 0 for exchangeable a,b and excludes 0 for a strong shift; sign-flip p-value
  roughly uniform under the null (mean in [0.35,0.65] over 200 reps with small n_perm) and < 0.01 under a strong effect;
- placebo p-value: < 0.01 when actual is clearly better, roughly uniform under exchangeability.
Use `import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))` at the top of the
test file so `from src.eval.metrics import ...` works. `src/__init__.py` and `src/eval/__init__.py` already exist.
Run the tests yourself and iterate until they pass. Final message: list of functions + test summary line.
