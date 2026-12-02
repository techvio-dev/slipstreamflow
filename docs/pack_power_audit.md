# Power audit for the two-hop pack stretch (#24)

Counts and power only. No pack model was trained and no pack result was read. The audit uses the
2018–2024 windows; the locked 2025 split was not read, and `scripts/audit_pack_power.py` refuses it.

## What was counted

A window is a leader–follower pair at one instant. It counts as a **two-hop window** when the pair
sits in a pack of 3–6 cars (consecutive gaps of at most 1 s) and the car two places away from the
target exists:

- follower → leader (target = leader): a car within 1 s behind the follower;
- leader → follower (target = follower): a car within 1 s ahead of the leader.

Counts are after the validity filter. "Scored" means every 4th window inside each battle, as in
the main analysis. Pack episodes use the pilot's definition (same set of cars, split when 5 s
apart). Train and validation come from the released dataset; the held-out Spanish GP comes from
an independent rebuild whose total (79,693 windows) matches the build record.

## Sample size

Follower → leader. The leader → follower counts are within 1% of these, except overtake labels.

| Split | Races | Windows in a 3–6 pack | Two-hop windows | Scored two-hop windows | Pack episodes | Battles | Scored overtake labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train 2018–2023 | 117 | 753,115 | 459,646 | 115,874 | 19,570 | 5,872 | 2,286 |
| Validation 2024 | 24 | 190,146 | 116,620 | 29,332 | 4,933 | 1,226 | 522 |
| Held-out Spanish GP | 6 | 27,617 | 16,675 | 4,199 | 711 | 252 | 66 |
| Test 2025 | | not read | | | | | |

- About 41% of windows are in a pack of 3–6 cars, and about a quarter of all scored windows are
  two-hop windows.
- All 3–6 pack episodes: 19,889 in train and 4,974 in validation. The pilot projected 23,000 and
  4,500.
- Every validation race has at least 536 scored two-hop windows. Two training races have none.
- Leader → follower has fewer overtake labels: 1,871 in train and 379 in validation.

Sample size is not the constraint.

## Power

The pack experiment would compare two trained systems on the same windows, with races as
clusters. As the noise estimate we use the existing 2024 comparison of the with-rival and
summary-only systems (mean of 3 seeds), restricted to the two-hop windows. "Smallest detectable
gain" is for a one-sided test at 5% with 80% power and 24 races.

| Family, direction | One-hop gain on two-hop windows | Race-clustered SE | Smallest detectable gain | Design effect |
|---|---:|---:|---:|---:|
| SlipstreamFlow, F→L | +2.2% | 2.0% | 4.9% | 50 |
| SlipstreamFlow, L→F | +2.1% | 1.5% | 3.8% | 35 |
| ST-GNN-SSM, F→L | −4.6% | 0.6% | 1.6% | 7 |
| ST-GNN-SSM, L→F | −3.3% | 1.6% | 4.1% | 36 |
| Kin-XGBoost, F→L | −0.2% | 0.13% | 0.33% | 2 |
| Kin-XGBoost, L→F | +0.9% | 0.40% | 0.99% | 5 |

- For SlipstreamFlow, the smallest detectable two-hop gain (3.8–4.9%) is about twice the whole
  gain from the adjacent rival (about 2%). A second-neighbour effect is expected to be smaller than
  the first-neighbour one, so the experiment is **not powered for SlipstreamFlow** on 24 races.
- The design effects show why: the difference between two trained neural systems varies mostly
  from race to race. 29,000 windows carry the information of about 600 independent ones. More
  windows would not help; more races or more seeds would.
- Kin-XGBoost can detect a gain of 0.3–1.0%, so it is the only family for which the experiment is
  powered. It showed almost no one-hop gain in the follower → leader direction.
- On all scored validation windows the same calculation gives a SlipstreamFlow F→L standard error of
  1.5% for a gain of 2.3%, which agrees with the reported one-sided p of about 0.06.

## Suggested threshold, to be fixed by the team before any pack run

1. **Population:** at least 25,000 scored two-hop windows in at least 20 races on the evaluation
   split. Validation meets it (29,332 in 24 races). 2025 has to be counted by the lead.
2. **Claim only what the design can detect:** state the smallest detectable gain next to any
   result. A null with SlipstreamFlow means "no gain above about 4–5%", not "no second-neighbour
   signal".
3. **If one confirmatory family is wanted, use Kin-XGBoost;** treat the neural families as
   exploratory unless more seeds are trained.

## Limits

- The noise estimate comes from a different contrast (with-rival against summary-only). Two pack
  models that differ only by the second neighbour's history may differ less from race to race, so
  the real experiment could be somewhat more sensitive. This was not measured.
- The power calculation uses a normal approximation with 24 clusters; with a t reference the
  detectable gains are about 3% larger.
- Packs of 7 or more cars (17% of windows; the chain is capped at 8) are outside the proposal's
  3–6 range and are not counted.

Numbers: [`artifacts/experiments/pack_power_audit.json`](../artifacts/experiments/pack_power_audit.json).

```bash
python -m scripts.audit_pack_power --split train=DIR --split val=DIR --split holdout=DIR \
    --val_scores SCORES --out artifacts/experiments/pack_power_audit.json
```
`DIR` holds `meta.parquet` and `tensors.npz`; `SCORES` holds the per-window validation scores
written by `scripts.score_test --split val`.
