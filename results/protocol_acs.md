# Registered protocol: ACS income (tabular, natural shift)

Registered: 2026-12-15, before any decision rule was evaluated on these worlds.
Before registration only the source model's validation accuracy and the
per-update gains of at most two smoke-test worlds were looked at.

## Data, model, worlds, menu

- Task: ACSIncome (PINCP > 50,000 USD), ACS 1-year PUMS person files 2014,
  2016, 2018 from census.gov; filter AGEP > 16, PINCP > 100, WKHP > 0,
  PWGTP >= 1. Occupation mapped to 23 major groups (codes changed in 2018),
  place of birth to US / five world regions. Built by `experiments/acs_build.py`.
- Source model f0: MLP (3 blocks: linear, batch norm, ReLU; widths 256, 256,
  128) trained on California 2014 (80 / 20 split, 20 epochs, Adam 1e-3, seed 0).
- Worlds: 50 states and DC except California x {2014, 2016, 2018} x batch
  size {16, 128} = 300 worlds of 1000 people each, random order.
  Held-out groups: the 9 census divisions.
- Menu (10 updates): bn, tent, tent_hi, pl, eata, sar, lame, t3a, cotta
  (Gaussian-noise augmentation), em (online EM prior correction).
  Learning rates as on CIFAR (`tta_modern.LR`). No update was tuned on these data.

## Rules

- Final method: the self-tuned nested rule (`rules_local.py`, row
  `self-tuned`), exactly as registered for CIFAR-100-C and ImageNet-C:
  16 candidates (CAG-blend and the nested rule on t in {-0.2, -0.1, 0} x
  kappa in {0, 0.25, 0.5, 0.75, 1}), chosen on the reference domains by
  two-fold swap, ties keep t = -0.1, kappa = 0.5; v3 pair point model, M = 10;
  alpha = 0.1.
- Optional: safe mode (H = 3, m = 3; row `self-tuned | mass H=3 m=3`).
- Comparisons: CAG-blend (`single v1`), nested + gate (v3, fixed t, kappa),
  every external method of `baselines_cached.py` (conformal, LTT and
  plug-in versions), always deploying the update that is best on calibration,
  and the oracle single update (reference only).

## Splits (reduced protocol, run on one CPU machine)

- Seen: N in {64, 160}, 10 random splits each.
- Held out: each census division once (9 splits).
- Shift (3 splits each): year 2014, 2016 -> 2018; batch 16 -> 128;
  batch 128 -> 16; income low -> high states (states with a share of
  positive labels below the median -> above).
- Sensitivity variants of the point model (M = 2, 5, 20, 50) are not run.

## Criteria (alpha = 0.1)

1. Seen N = 64, N = 160 and held out: the final method has harm <= 10 % and
   gain >= CAG-blend - 0.1 in each bucket.
2. Seen N = 160 and held out: the final method's gain is at least that of the
   best external method with harm <= 12 %.
3. Shift: the final method has harm <= 10 % under the year and both batch
   shifts. Safe mode has harm <= 10 % in all four shift scenarios.

## Predictions (not criteria)

- Always adapting harms a large share of worlds for at least one update
  (tabular TTA is known to be fragile).
- The income low -> high scenario is a class-prior shift; we expect at least
  one rule without safe mode to exceed 10 % harm there, as on CIFAR.
- Gains are smaller than on the image benchmarks, because f0 is already
  close to the Bayes rate on part of the states.

## Change log

2026-12-17 (after the registered results below were computed and checked): the same rules,
unchanged, were also run on all 118 official FlipBench splits (seen N in {20, 64, 160, 240} x 20,
each division held out twice, four shift scenarios x 5; `scripts/run_rules_acs_full.sh`, outputs
`*_acs_tta_full.txt`), so that the FlipBench paper and its harness use one protocol. The registered
predictions were judged on the reduced protocol and are not re-judged; the paper reports the
official-split numbers.

## Results (evaluated after registration, code unchanged)

Final method = self-tuned CAG-Nest; safe mode = kernel mass gate (H = 3, m = 3).
Harm rate (%) / mean gain (accuracy points); f0 accuracy 0.791.

| Bucket | Final method | CAG-blend | Best external (harm <= 12 %) | Oracle single update |
|---|---|---|---|---|
| Seen N = 64 (10 splits) | 3.7 / 0.10 | 3.1 / 0.05 | - | 0.0 / 0.61 |
| Seen N = 160 (10 splits) | 3.1 / 0.08 | 3.9 / 0.07 | learned selector 7.8 / 0.07 | 0.0 / 0.61 |
| Held out divisions (9) | 6.6 / 0.26 | 7.9 / 0.08 | learned selector 6.2 / 0.04 | 0.0 / 0.57 |

| Shift (3 splits) | Final method | Safe mode | CAG-blend |
|---|---|---|---|
| year 2014,2016 -> 2018 | 6.3 / 0.07 | 6.3 / 0.07 | 17.0 / 0.05 |
| batch 16 -> 128 | 16.7 / 0.39 | 0.0 / 0.00 | 14.9 / 0.19 |
| batch 128 -> 16 | 0.7 / 0.01 | 0.0 / 0.00 | 0.0 / 0.00 |
| income low -> high states | 34.0 / -0.19 | 32.7 / -0.17 | 0.0 / 0.00 |

Criteria: 1 passes (3/3); 2 passes (2/2; at N = 160 by 0.01 points);
3 fails in two of seven checks: the final method under batch 16 -> 128
(16.7 %) and safe mode under income low -> high (32.7 %).
Always deploying the update best on calibration harms 59-61 % of worlds.
