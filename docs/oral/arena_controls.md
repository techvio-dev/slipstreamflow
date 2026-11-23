# Oral guide: the controlled simulator (F1-CorridorArena)

On real races we never know whether two cars react to each other. The simulator produces race-like
data in which we *do* know, with the same observations as the real data, so we can measure how often
our test raises false alarms and how strong an interaction it can detect. It turned out to be the
methodological core of the project.

## Code map

| File | What it does |
|---|---|
| `src/arena/sim.py` | The simulator: two cars on a 1-D corridor, the regimes, window extraction |
| `src/arena/calibrate.py` | Calibration from a 2023 training race only |
| `src/arena/forecast_test.py` | The directional test applied to simulated windows: restricted and full models, test-time placebo, refit placebo |
| `scripts/run_stage3_arena_eval.py` | Repeated simulations per regime and rejection rates, including the MLP forecaster |
| `artifacts/stage3_arena/*.json` | Results of every power study |

## The simulator

- Two cars on the same stretch of track; each follows its own speed envelope with its own pace and
  noise. The observations are progress, gap, speed, throttle and brake, as in the real data.
- **Calibration** from the 2023 Bahrain training race (never validation or test data): free-air speed
  envelope 62–303 km/h, car-to-car pace spread 0.86%, pace noise 4.7% with a 3.7 s correlation time,
  braking-point variability 12.7 m, and progress-measurement noise matching the audit (1.5 m).
- **Windows** are selected exactly as on real data (prefix-only, time gap at most 1 s).

## The regimes

| Regime | What happens | What it measures |
|---|---|---|
| A, independent | Each car follows its own envelope; no interaction | False-positive rate |
| B, leader to follower | Aerodynamic wake: dirty air costs the follower up to 3% of corner speed, the tow adds up to 2% on straights, fading with the time gap | Power |
| B, follower to leader | Defence: within 0.6 s, if the follower is not dropping back, the leader enters braking zones up to 2.5% slower | Power |
| C1, hidden local condition | A grip or wind change on one section hits both cars; the forecaster cannot see it | Shared-context false positives |
| C2, hidden global drift | A slowly drifting pace factor shared by both cars | Shared-context false positives |

## The test inside the simulator

The same comparison as on real data: a restricted model (own history, circuit ahead, initial gap,
closing speed) against a full model (plus the rival's 4 s history). Each gives 20 samples and is scored
with the fair energy score, with a one-sided sign-flip test clustered by episode. Forecasters: ridge
regression with Gaussian errors (linear), and an MLP (flexible).

## What it showed (pilot, 8 replications per setting)

| Comparison | A (no interaction) | B (interaction) | C (hidden conditions) | Reading |
|---|---|---|---|---|
| Linear model vs retrained summary | 50% / 100% | 62–100% | 50–100% | Invalid: a misspecified model uses the rival as a sensor of track phase |
| MLP vs retrained summary | 0% / 12% | up to 25% | 0–12% | Calibrated, but little power at this scale |
| MLP vs test-time placebo | 100% | 100% | 100% | Invalid: substitute inputs are out of distribution |
| MLP vs refit placebo | 75% / 50% | 62–88% | 75–88% | Detects information created by selection |

(Two numbers: follower-to-leader / leader-to-follower. Nominal level 5%.)

- **Selection effect.** Cars that stay close tend to have similar pace. With constant per-car pace, the
  rival's history improves the forecast by 2.6–6.4% with no interaction at all; giving the model its
  own previous lap only partly removes this.
- **At realistic size** (126,000 training windows, about 50,000 test windows, 6 replications): the
  retrained-summary comparison never rejected under A. The refit placebo's floor under A was +0.49%
  (follower to leader) and +0.65% (leader to follower); under true coupling it reached +0.92% and
  +0.84%.
- **Consequence:** rival information is expected even without interaction. The claim is therefore
  *excess* information over this calibrated no-interaction reference, plus signatures that selection
  cannot produce.

## Open questions

- **Power.** Real effects are of order 1%, so detection needs very large samples; the 2025 test has
  461,074 windows.
- **Replications.** 6 replications at realistic size are too few to check a 10% false-positive rate,
  and the three real model families have not been run in the simulator yet. Both are issue #11.

## Likely questions

1. **Why build a simulator?** It is the only place where we know whether cars interact, so it is where
   we can measure the test's false-positive rate and power.
2. **Why calibrate it on a training race?** So nothing from validation or test data leaks into the
   design of the test.
3. **Why does a linear model find interaction that is not there?** It cannot model the track
   nonlinearly, and the rival's position tells it where the ego is in the corner, so the rival looks
   informative.
4. **What do Regimes B and C test?** B is a positive control (power); C checks whether hidden shared
   conditions create false alarms.
5. **Why is a test-time placebo invalid?** A flexible model never saw mismatched histories, so any
   substitute degrades it even without interaction.
6. **Why does even the refit placebo reject in Regime A?** Selection: being close implies similar
   pace, so the rival's history carries real, non-interactive information about the ego.
7. **What does "calibrated" mean?** Under the null, the test rejects at about the nominal rate.
8. **Why is power the main open problem?** The effects are around 1% of the score, and the
   window-to-window noise is large; only big samples detect them.
9. **How does the simulator enter the final decision?** Rule 3: the real gain must exceed the 95th
   percentile of the same gain under Regime A.
10. **What are the simulator's limits?** It is one-dimensional, with scripted behaviour and no real
    strategy. It validates the statistics, not the drivers' behaviour.
