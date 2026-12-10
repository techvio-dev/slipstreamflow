# Impact: the answer to "so what?"

The professor asks this every time, so open with it and come back to it at the end.

## The 30-second answer

1. **A warning, and a test that catches the problem.** Forecasters for self-driving cars, robots and
   sports often say their model "uses the other agent". Our simulator shows that this credit can be
   fake: cars that ignore each other still make each other look predictive, and some common tests raise a
   false alarm in up to 100% of such runs. We give a check to run first: simulator replications where the
   cars do not interact, plus a pre-registered comparison. Any multi-agent claim can use it. This is the
   main scientific contribution.
2. **A result that holds up.** Seeing the rival makes the forecast better on a season the model never
   saw: +1.6% on 2025, one-sided p = 0.034, pre-registered and scored once. The gain stays positive
   when the regulations change: +9.1% on 2026, with no refit.
3. **Something a team or broadcaster could use today.** Each forecast covers both cars for 8 s with
   calibrated odds and takes 0.1–6 ms, so it can run live. Three uses:
   - a "ghost" reference for debriefing a battle;
   - overtake odds for broadcast graphics;
   - AI opponents for driver-in-the-loop simulators. The offline RL extension is the first step.

## The numbers to have ready

| Claim | Number | Source |
|---|---|---|
| Confirmatory gain from the rival, 2025 | +1.6%, one-sided p = 0.034 | report §7 |
| Same, 2024 rehearsal / 2026 transfer | +2.3% / +9.1% | report §5, §8 |
| Common tests are not safe | false alarms in up to 100% of non-interacting runs | report §3 |
| 8 s range after calibration | coverage 60% → 75% | report §5 |
| Speed | 0.1 ms (XGB), 0.23 ms (GNN), about 6 ms (Flow, 10 steps) | report §5 |
| Distance error vs physics, demo clips | 8 s: about 12 m vs 60 m on 2024 clips; 8–9 m vs 55 m on Qatar 2026 | playback viewer, exploratory |
| Overtake odds, Qatar 2026 demo battle | pass probability about 27% on windows that ended in the pass vs 3% on the others (FLOW) | playback data, exploratory |
| Car or driver | beating the ghost tracks the car (Spearman 0.68 with the constructors' order); teammate gaps ≤ about 1.5 m per 8 s | `artifacts/experiments/teammate_residuals_2024.json`, exploratory |

## What we do *not* claim

- We have not proven that drivers react to each other. The gain fits interaction, but shared context
  could produce some of it (see the ghost car result).
- The model is not race strategy advice. It does not model tyres, fuel or pit stops.
- The demo numbers come from a handful of clips and illustrate the method. They are not scores.

## "Qatar 2026 was unseen. How did it get the positions and overtakes right?"

- **The positions are real, not predicted.** The solid cars replay the real Qatar 2026 telemetry. The
  model only predicts the ghost, and each ghost covers the next 8 s.
- **Every forecast starts from the present.** At the start of each clip the model sees the last 4 s
  of both cars: position along the lap, speed, throttle, brake, gear and DRS. It also sees the
  qualifying lap and its own car's previous lap at the same points. It knows where the corners are
  from those laps, not from having seen Lusail. "Unseen" means it was never trained or tuned on this
  race. It still reads the race as it happens, the way a live system would.
- **The inputs say nothing about the circuit, the team or the driver.** They are relative progress and
  speed profiles, so what the model learned from 2018–2023 carries over to a new track.
- **It gives odds, not certainties.** On the overtake windows it gave the pass about 27%. That is much
  higher than the 3% it gave elsewhere in the same battle, but it is not a call that the pass will
  happen. Several of the clips came out differently from the most likely outcome.
- **We chose the clips.** The battle was picked automatically, as the one with the most overtake
  windows. That makes the demo interesting to watch. It does not measure accuracy: for accuracy, cite
  the full 2026 transfer study (20 races, all windows).
