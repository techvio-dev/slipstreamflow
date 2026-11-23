# Oral guide: flow matching (SlipstreamFlow)

SlipstreamFlow is the project's generative model: from 4 observed seconds it produces 20 joint
scenarios of both cars' next 8 seconds. This guide covers what it learns, how it samples, the
architecture, the training choices and what went wrong.

## Code map

| File | What it does |
|---|---|
| `src/models/slipstream_flow.py` | The model: prefix encoder, velocity network (DiT blocks), loss, sampler |
| `src/models/train_nn.py` | `Prep` (train-fitted scalers and residual targets), batches, the training loop |
| `src/models/common.py` | `make_view` (ego-centred inputs) and the kinematic extrapolation the targets are anchored to |
| `scripts/train_full.py` | Full-study training: settings below, temperature chosen on 2024 validation |
| `src/models/registry.py` | Load a finished run; `sample_run(..., nfe)` |
| `scripts/nfe_study.py` | Accuracy against the number of integration steps (issue #7) |

## What is learned

**Target.** The joint 8 s future of both cars (30 steps of 0.267 s), as progress *residuals* relative
to the ego's kinematic extrapolation along the qualifying speed profile, standardised per horizon:
`x1` has shape 30 x 2 (30 x 1 for the summary-only twin, which predicts only its own car).

**Flow matching** (Lipman et al., 2023). Draw noise `x0 ~ N(0, I)` and join it to the data `x1` with a
straight path `x_t = (1 - t) x0 + t x1`, for `t` from 0 to 1. Along this path the velocity is constant:
`dx_t/dt = x1 - x0`. A network `v(x_t, t | context)` is trained to regress it:

`loss = E over t, x0, x1 of || v(x_t, t | context) - (x1 - x0) ||^2`

The minimiser is the conditional expected velocity. Its flow carries the noise distribution to the
distribution of futures given the context (the conditional flow matching result).

**Sampling.** Draw `x0` (scaled by a temperature T), then integrate `dx/dt = v(x, t | context)` from 0
to 1 with explicit Euler steps; the number of steps is the NFE (function evaluations). Undo the
standardisation and add the kinematic extrapolation to get metres. T in {0.6, 0.8, 1.0} is chosen per
run on 2024 validation by energy score.

**Relation to diffusion models.** Same family of continuous-time generative models. Straight paths
give a plain regression loss, no noise schedule and a deterministic ODE sampler that needs few steps,
which suits 60-dimensional trajectories.

## Architecture (full study: width 192, 6 blocks, 4 heads)

- **Prefix encoder.** A 3-layer Transformer over 15 ego tokens (speed, throttle, brake, gear, DRS and
  progress), 15 rival tokens (gap and relative speed to the ego, plus the rival's own channels), and one
  context token (circuit ahead, initial gap, closing speed, own previous lap, kinematics). Learned
  time and role embeddings. The summary-only twin drops the rival tokens.
- **Velocity network.** 30 future tokens pass through 6 DiT blocks: self-attention over the future,
  cross-attention to the encoded prefix, then an MLP.
- **adaLN-Zero.** Each block's LayerNorms are scaled and shifted by a projection of (time embedding +
  pooled context), with zero-initialised gates, so every block starts as the identity. This stabilises
  deep conditional training (from the DiT paper).
- **QK-norm.** LayerNorm on queries and keys bounds the attention logits.
- **Joint output.** Both cars come out of one sample, so each sample is a coherent scenario; duel
  outcome probabilities are computed from the 20 joint samples.

## Training choices (scripts/train_full.py)

AdamW (weight decay 1e-4), one-cycle learning rate peaking at 1e-4, batch 1,024, up to 30 epochs,
early stopping with patience 4 allowed only after 60% of the epochs (the one-cycle schedule must decay
first), gradient clipping at norm 1, full fp32, best checkpoint by validation energy score. Validation
uses 4,096 windows, 20 samples and 10 Euler steps.

## Design decisions and why

1. **Trajectory space, not a latent space.** Compression could blur 0.1 s gaps and overtakes; a VAE
   latent variant is only an optional extension, kept if it preserves them.
2. **Residuals on physics.** Correcting the kinematic extrapolation leaves a small, nearly zero-mean
   target. The same trick cut the recurrent model's drift in the pilot from 17.7 m to 9.7 m.
3. **A retrained summary-only twin**, identical except for the rival tokens, so the comparison isolates
   the rival's history.
4. **20 samples and 10 Euler steps**: a compromise between accuracy and cost, measured in issue #7.

## What went wrong, and the fixes

- **Divergence at full scale.** In bf16 mixed precision, gradient norms exploded (up to about 1e18) and
  validation scores swung between 0.48 and 2.25. Fix: QK-norm attention, fp32, and the learning rate
  halved to 1e-4. After it, the median gradient norm was 0.7 (maximum 33) and SlipstreamFlow became
  the best family (validation energy score 0.275).
- **Corrupt windows.** Lap-wrap glitches gave residual targets of up to 5,260 m and NaN losses. Fix: a
  validity filter (0.8% of training windows) and a NaN-guarded training loop.
- **Early stopping too early** under the one-cycle schedule: only allowed after 60% of the epochs.
- **Clipping check** (3 seeds each): clipped 0.275 ± 0.005, unclipped 0.283 ± 0.006 at training time. On
  the issue #7 windows, clipping helps by about 2% everywhere (0.293 against 0.300). Its clearest effect
  is stability: the seed spread on heavy-tailed windows falls from 0.019 to 0.002.

## Accuracy against inference cost (issue #7)

Each Euler step costs the same, so time grows linearly with NFE. On 29,208 validation windows (20
samples each, RTX 5000 Ada, mean of 3 seeds): 0.358 at 1 step (0.65 ms per window), 0.324 at 2, 0.303
at 4, 0.294 at 8, 0.291 at 16 and 0.290 at 32 (20.4 ms). Accuracy flattens after about 8 steps, so the
10 used in training sit at the knee. ST-GNN-SSM scores 0.317 at 0.23 ms and Kin-XGBoost 0.385 at 0.09 ms:
at equal cost the SSM is better, and SlipstreamFlow wins from 4 steps on. Results and plot:
`artifacts/nfe_study/full/` (PR #36).

## Likely questions

1. **Why flow matching rather than a diffusion model?** Same family, but a plain regression loss, no
   noise schedule, and deterministic sampling in few steps.
2. **What exactly does the network learn?** The expected velocity `E[x1 - x0 | x_t, t, context]`,
   whose flow maps noise to the distribution of futures given the context.
3. **Why is the regression target `x1 - x0`?** It is the derivative of the straight path with respect
   to `t`.
4. **How do you sample?** Noise times T, then NFE Euler steps from t = 0 to t = 1, then undo the
   scaling and add the kinematic extrapolation.
5. **What does the temperature do?** It scales the starting noise: lower T gives sharper, less diverse
   samples. It is chosen on validation, never on test.
6. **Why adaLN-Zero?** Conditioning by scale and shift with zero-initialised gates makes each block
   start as the identity, which keeps deep conditional training stable.
7. **Why QK-norm?** It bounds the attention logits; it fixed the gradient explosion seen at scale.
8. **How do the two cars stay coherent?** Both are generated together in one sample, so outcome
   probabilities can be read from joint scenarios.
9. **How is a generative forecaster evaluated?** Proper scores (energy score, variogram score for the
   joint structure), log loss and Brier score for outcomes, and diagnostics of the generated sequences
   (distributions, braking timing, motifs, diversity against memorisation).
10. **What is the cost of more steps?** Linear in NFE. Accuracy improves quickly up to about 8 steps
    and then flattens: 0.294 at 8 steps against 0.290 at 32, for a quarter of the cost.
