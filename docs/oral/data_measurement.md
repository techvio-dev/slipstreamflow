# Oral guide: data and the measurement audit

Everything downstream depends on two things: knowing where each car is along the track, accurately
enough to resolve sub-second gaps, and never letting future information leak into the inputs. This
guide covers the sources, the progress estimate, the Step-0 audit, the windows and labels, and the
leakage controls.

## Code map

| File | What it does |
|---|---|
| `src/data/sources.py` | Downloads and caches tif1 sessions, OpenF1 streams (at most 3 requests/s and 30/min) and TUMFTM track outlines |
| `src/data/geometry.py` | Reference path from the qualifying lap, arc-length projection, alignment to TUMFTM |
| `src/data/progress.py` | Progress along the track S(t): raw-position, fused and causal estimators; resampling to the grid |
| `src/data/race_grid.py` | One race as a (drivers x time) grid, cached |
| `src/data/encounters.py` | Prefix-only window selection, battles, packs, the ghost car, outcome labels |
| `src/data/dataset.py` | Model tensors per window; `quality_mask` (validity filter) |
| `src/audit/*.py`, `scripts/run_stage1_audit.py` | The Step-0 audit: timing, gap accuracy, pass resolvability, lateral, OpenF1 cross-checks |
| `scripts/ingest_full.py`, `scripts/build_dataset.py` | Full-study ingestion and dataset build |

## Sources

- **tif1**: FastF1-format lap tables and telemetry from the TracingInsights mirror, 2018 onward.
  FastF1's own download has needed an F1 TV login since October 2026, so this is our FastF1 channel.
- **OpenF1** (2023 onward): raw position and car-data streams, official intervals, positions,
  overtakes and race-control messages, used for cross-checks.
- **TUMFTM racetrack database**: circuit centre lines and track widths.
- Everything is fetched by scripts and cached; the repository holds code, not data.

## Where is each car? Progress along the track

- **Reference path.** The fastest qualifying lap of the same weekend, resampled every metre, with arc
  length 0 at the timing line. Qualifying is driven before the race, so the reference carries no race
  information. Raw coordinates arrive in decimetres and are converted to metres.
- **Projection.** Each position sample is projected onto the reference path. The projection is
  sequential: the expected position picks the branch, which matters where a circuit passes close to
  itself.
- **Two estimators**, judged against ground truth:
  - *pos*: the projected raw positions, interpolated monotonically in time;
  - *fused*: the speed integral carries the fast dynamics, and a low-passed position residual
    (sigma 1.5 s) removes its drift.
- **Causal versions** use only samples up to the current time and feed the model inputs. The smoothed
  versions define the targets and labels.

## The Step-0 audit

Ground truth is the timing-loop system: sector-line crossing times at millisecond resolution,
physically independent of the position feed.

- **Gap accuracy**, robust spread of our gap minus the loop gap: 0.036 s median, about 2.7 m (fused);
  0.038 s for the causal version; 0.064 s from raw positions alone.
- **Timing:** all cars are sampled at the same instants, 4.17 Hz.
- **Passes:** 85% of 289 loop-confirmed green-flag passes appear as one clean sign change of the gap.
- **Lateral position is synthetic.** It is snapped to one racing line: two cars side by side during
  real passes are 2.7 cm apart (median). The pre-registered lateral rule fails, so the study is
  longitudinal only, as the proposal planned for that case.

## Windows, battles and labels

- **Grid:** 0.267 s steps; a 4 s prefix (15 steps) and an 8 s future (30 steps).
- **Prefix-only selection:** a window qualifies from causal information up to the forecast point only.
  The time gap must be at most 1 s, under green flag, with no pit stop, from lap 2 on. Nothing about
  the future is required, so quiet following is included alongside passes.
- **Battles:** consecutive windows of the same pair (pauses up to 3 s bridged). They are the unit for
  splitting and for thinning (every 4th window inside a battle when scoring).
- **Packs:** 3–6 cars in a chain. **Ghost car:** the same-lap car 4–15 s ahead, a negative control
  that drives the same corners but cannot interact.
- **Labels (4 classes)** use the time gap at the end of the 8 s, from the smoothed data: overtake (the
  order is reversed for at least the last 4 steps), gap closed (the time gap fell by at least 0.10 s),
  dropped back (it rose by at least 0.10 s), otherwise no change.

## Leakage controls

- **Splits by season:** training on 2018–2023, validation on 2024, and 2025 locked for one final
  evaluation. Spanish GP races of 2018–2023 are held out of training. Battles never cross splits.
- **Train-only fitting:** every scaler, threshold and reference statistic is fitted on training data.
- **Truncation test:** prefixes rebuilt from telemetry cut at the forecast point match the stored ones
  to 1.5e-5 m, so no future sample influences an input.
- **Validity filter:** windows with impossible implied speeds or gaps are removed for every model
  alike: 14,952 training windows (0.8%) and 845 validation windows (0.2%).

## Scale of the full study

173 races from 2018 to 2025, 171 usable. Windows: 1,842,028 training, 448,003 validation, 461,074 test,
and 79,693 held-out Spanish GP. Each pilot race gave about 17,000 windows, 105 duels and 186 packs;
overtakes occur in 2.3% of training windows.

## What went wrong, and the fixes

- FastF1 began returning HTTP 401, so the pipeline switched to tif1 and cross-checks against OpenF1.
- A truncation test first found a 1,492 m leak from the lap-offset correction. Fixed with the
  sequential projection and a causal rolling median.
- Some 2018 races lack position data: one was skipped, and others use interpolated positions with a
  guard band.
- Lap-wrap glitches produced impossible windows (residuals up to 5,260 m) that broke training. They are
  handled by the validity filter; finding their root cause is issue #20.

## Likely questions

1. **Why progress along the track instead of x and y?** Lateral position is synthetic, and the
   question is about longitudinal racing; arc length gives one meaningful coordinate per car.
2. **How do you know the gap is accurate?** It is checked against the timing loops, an independent
   ground truth: 0.036 s median error.
3. **Why use a qualifying lap as the reference?** It has the same layout but contains no race
   information, so it cannot leak race outcomes.
4. **What is the difference between causal and smoothed channels?** Inputs may only use the past;
   targets and labels may use smoothing across the future, because they are what is predicted.
5. **What is prefix-only selection, and why?** Choosing windows by what happens later would bias the
   sample towards passes; selection uses only information available at the forecast point.
6. **Why define outcomes on the time gap, not metres?** A gap in metres shrinks sharply when both cars
   brake even if neither gains; the time gap does not.
7. **How do you rule out leakage between splits?** Season splits, battle-level grouping, train-only
   fitting, and the truncation test.
8. **Does the validity filter bias the comparison?** No: it is fixed before modelling, applies to every
   model and variant alike, and removes under 1% of windows.
9. **How did you find that lateral position is synthetic?** During loop-confirmed side-by-side passes
   the two cars' coordinates were only 2.7 cm apart.
10. **Why is 4.17 Hz enough?** At about 0.24 s per sample, the 0.267 s grid loses little, and the
    audit shows sub-0.04 s gap accuracy after fusing speed and position.
