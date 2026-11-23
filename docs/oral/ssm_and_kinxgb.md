# Oral guide: the recurrent graph model (ST-GNN-SSM) and the classical baseline (Kin-XGBoost)

Two of the three model families. Both forecast 20 possible 8 s futures, and both are built on top of a
physics extrapolation, so they only learn corrections to it.

## Code map

| File | What it does |
|---|---|
| `src/models/ssm.py` | Multiscale diagonal state-space layer (LRU / S4D style, pure PyTorch) and its residual block |
| `src/models/st_gnn_ssm.py` | ST-GNN-SSM: per-car SSM stacks, directed graph attention between cars, correlated noise, rollouts |
| `src/models/kin_xgb.py` | Kin-XGBoost: kinematic mean, XGBoost residual model, block-resampled errors, outcome classifier |
| `src/models/common.py` | `make_view` (ego-centred inputs), `kin_extrapolate` (the physics baseline) |
| `src/models/train_nn.py` | Training loop shared with SlipstreamFlow |

## The physics baseline everything builds on

`kin_extrapolate` rolls the car forward along the qualifying lap's speed profile, scaled by the car's
current pace relative to that profile. It already explains most of an 8 s future. Every model predicts
the *residual*: what the car does beyond this extrapolation.

## ST-GNN-SSM

**State-space layer.** For each channel, a complex diagonal recurrence:

`h_t = lambda * h_(t-1) + gamma * (B x_t)`,  `y_t = Re(C h_t) + D x_t`,  `lambda = exp(-nu + i theta)`

- **Stable by construction:** `nu = exp(log_nu) > 0`, so `|lambda| < 1`.
- **Multiscale:** decay time constants are initialised log-uniformly between a short and a long
  horizon (in seconds), so some states react to braking within a step and others track pace over
  seconds.
- **Normalised:** `gamma = sqrt(1 - |lambda|^2)` keeps the state's energy constant (LRU, Orvieto et
  al., 2023).
- **Two ways to run it:** a sequential scan over sequences (at most 45 steps here) for training, and an
  O(1) `step` update for autoregressive rollouts.
- **The block:** pre-norm residual, LayerNorm then SSM then GELU then a gated linear unit.

**Graph between the two cars.** Nodes are the ego and, in the full version, the rival. At every step
each node is updated by its SSM stack, then receives a directed attention message from the other node
with edge features (gap, relative speed). The summary-only twin has only the ego node.

**Output: correlated noise.** Each node predicts a Gaussian progress increment whose mean is the
kinematic increment plus a learned correction. The noise shares a scene component:

`eps_i = sigma_i * (rho_i * z_scene + sqrt(1 - rho_i^2) * z_i)`

so both cars can brake or accelerate together, as they do on track.

**Training and sampling.** Teacher-forced over 45 steps (15 observed + 30 future) with a Gaussian
likelihood; learning rate 1e-3; full-study size: width 128, 3 layers, 64 states. Sampling rolls out
20 futures step by step, feeding each sampled step back in.

## Kin-XGBoost

- **Mean:** the kinematic extrapolation, plus an XGBoost model of the standardised 8 s residual
  trajectory, compressed to 8 principal components (400 trees, depth 6, learning rate 0.05,
  subsample 0.8).
- **Randomness:** add *whole* 8 s residual trajectories drawn from out-of-fold training residuals of
  windows in the same stratum (ego speed quintile x braking zone ahead). This is a block bootstrap, so
  the timing of errors stays realistic; out-of-fold residuals avoid optimism.
- **Outcomes:** a separate XGBoost 4-class classifier gives duel-outcome probabilities directly.
- **Role:** a classical baseline that is hard to beat, as the course requires; it is the shallow
  model in the comparison.

## Results so far (2024 validation, energy score, lower is better, follower to leader)

| model | with rival history | summary only |
|---|---|---|
| ST-GNN-SSM | 0.295 | 0.281 |
| Kin-XGBoost | 0.364 | 0.364 |
| SlipstreamFlow (for reference) | 0.275 | 0.285 |

- ST-GNN-SSM is better *without* the rival's history: extra inputs add noise for this model.
- Kin-XGBoost's outcome classifier beats the base rate: log loss 0.937 with the rival and 0.955
  without, against 1.106 for the base rates.
- Kin-XGBoost's 8 s spread is about 1.6 times too wide (spread/skill), so calibration is issue #8.

## What went wrong, and the fixes

- **SSM drift.** Trained on raw increments, the autoregressive model drifted to a 17.7 m median error
  at 8 s in the pilot; the physics-residual parameterisation cut it to 9.7 m.
- **Teacher forcing off by one.** The pilot found an off-by-one error in the teacher-forced targets
  and fixed it before any full-scale run.
- **Ghost-car anomaly.** With the ghost car's history, ST-GNN-SSM gets 18% worse while the other models
  slightly improve. It is under investigation (issue #10).
- **Duel-outcome probabilities from neural samples were worse than the base rate.** The cause was a
  label bug: the time gap was approximated as distance divided by speed. PR #29 fixed it. Agreement
  with the stored labels rose from 66% to 93%, and both neural models now beat the base rate on
  validation (log loss 1.02–1.03 against 1.12; issue #9, closed).

## Likely questions

1. **What is a state-space model and how is it related to an RNN?** A linear recurrence on a hidden
   state with a nonlinear readout and stacking; it is an RNN whose transition is diagonal, complex
   and stable, which trains well and runs step by step.
2. **Why is it stable?** `|lambda| = exp(-nu) < 1` because `nu` is parametrised as a positive exponential.
3. **Why several time scales?** Racing mixes fast events (braking within a step) with slow ones (pace
   over seconds); log-uniform decays cover both.
4. **What does the graph attention add?** A learned, directed message from the other car at every
   step, using the gap and relative speed as edge features.
5. **Why correlated noise?** Two cars in the same corner brake together; independent noise would make
   their joint futures unrealistic.
6. **Teacher forcing versus rollouts?** Training feeds the true previous step; sampling feeds the
   model's own samples, which is where drift appears, hence the physics anchor.
7. **Why does Kin-XGBoost resample whole residual trajectories?** To keep errors correlated over time;
   independent per-step noise would give jagged, too-narrow paths.
8. **Why out-of-fold residuals?** In-sample residuals are too small because the model has fitted
   them; out-of-fold residuals reflect real error.
9. **Why does the classical baseline matter?** The course requires shallow and deep models, and it
   shows how much the deep models add beyond physics plus boosting.
10. **Why might the rival's history hurt ST-GNN-SSM?** More inputs mean more variance; if the rival
    adds little real information, the model fits noise. The summary-only twin then wins.
