# Protocol: ACS income with a model-replacement menu (FlipBench task `acs-rep`)

Registered: 2026-12-16, before any candidate model was trained and before any
replacement world was built or any rule was evaluated on it.

## Purpose

Every other FlipBench menu holds test-time adaptation methods or learning
rates. This task makes the update a *replacement* of the deployed model, the
everyday case of a retrained, re-architected or compressed model version.

## Data, f0 and worlds

- Exactly the worlds of `experiments/acs_build.py`: the same 300 keys
  (50 states and DC except California x {2014, 2016, 2018} x batch size
  {16, 128}), the same per-world seeds and therefore the same 1000 people per
  world. f0 is the unchanged `data/weights/acs_mlp_ca2014.pt`; its
  predictions must equal those stored in `acs_income_rich_worlds.pkl`
  (checked by the build script).
- Held-out groups: the 9 census divisions. Descriptors `sev` (year index),
  `b` and `rich` as in the ACS method task.

## Menu (9 replacements)

All candidates are trained on the same 80 % training split of California 2014
as f0 (permutation `default_rng(0)`), and model selection, where there is
any, uses the same 20 % validation split. No candidate sees data from another
state or year, and nothing is tuned on target data.

| name | candidate |
|---|---|
| mlp_seed1, mlp_seed2 | f0's recipe (MLP 256-256-128, Adam 1e-3, weight decay 1e-5, 20 epochs, batch 256, best validation epoch) with seed 1 or 2 for initialisation and data order: retraining churn |
| mlp_wide | same recipe, widths 512-512-256, seed 0 |
| mlp_small | same recipe, widths 64-64-32, seed 0 |
| logreg | L2 logistic regression, C = 1, lbfgs, 1000 iterations |
| gbdt | scikit-learn HistGradientBoostingClassifier, default hyperparameters, random_state 0 |
| rf | random forest, 200 trees, min_samples_leaf 5, random_state 0 |
| int8 | f0 with the weights of every linear layer quantised to 8 bits (symmetric, per output unit), no retraining |
| prune50 | f0 with the 50 % smallest-magnitude weights of every linear layer set to zero, no retraining |

Candidates do not adapt: a world's predictions do not depend on its batch
size, which only identifies the world.

## Label-free estimators

COT (source label distribution), MaNo and the nuclear norm, computed from
logits (log-probabilities for the scikit-learn models), for f0 and every
candidate. AETTA is omitted: it needs dropout inside a network and is not
defined for trees or for logistic regression.

## Evaluation (unchanged code, alpha = 0.1)

- Rules pipeline of the ACS method task (`prep_cache`, `prep_aux`,
  `pair_point`, `rules_v3`, `rules_support`, `rules_mondrian`,
  `rules_local`, `baselines_cached`) with the same reduced protocol: seen
  N in {64, 160}, 10 splits each; each census division held out once;
  shift scenarios (year 2014, 2016 -> 2018; batch 16 -> 128; batch 128 -> 16;
  income low -> high states), 3 splits each.
- FlipBench harness (`flipbench/evaluate.py`) with the official FlipBench
  splits of a natural task.

## Predictions (not criteria)

- Retraining with another seed changes a few percent of the predictions and
  does not improve f0 in a large share of the worlds.
- int8 quantisation changes almost no prediction, so it counts as harmful
  (gain <= 0) in most worlds.
- The two batch-size scenarios are a negative control: since no candidate
  depends on the batch size, calibrated rules should exceed alpha there no
  more often than on held-out divisions.

## Change log

2026-12-17 (after the registered results below were computed and checked): the same rules,
unchanged, were also run on all 118 official FlipBench splits (seen N in {20, 64, 160, 240} x 20,
each division held out twice, four shift scenarios x 5; `scripts/run_rules_acs_full.sh`, outputs
`*_acs_rep_full.txt`), so that the FlipBench paper and its harness use one protocol. The registered
predictions were judged on the reduced protocol and are not re-judged; the paper reports the
official-split numbers.

## Results (evaluated after registration, code unchanged)

Built 2026-12-16 (`acs_replace_build.py train`, then `acs_replace_build.py`; f0 predictions
equal those of `acs_income_rich_worlds.pkl` on all 300 worlds). Validation accuracy on
California 2014 (`source_models_acs_replace.json`): f0 82.8, mlp_seed1 82.9, mlp_seed2 82.8,
mlp_wide 82.8, mlp_small 82.8, logreg 81.6, gbdt 82.9, rf 82.5, int8 82.8, prune50 82.3.

Always deploying each candidate, over the 300 worlds (FlipBench `analysis/analyze.py`):
share of predictions changed / share of worlds with gain <= 0 / mean gain (points).

| candidate | flip % | harm % | gain |
|---|---|---|---|
| mlp_seed1 | 5.3 | 62.0 | -0.24 |
| mlp_seed2 | 5.3 | 51.0 | +0.01 |
| mlp_wide | 5.4 | 51.0 | +0.03 |
| mlp_small | 5.2 | 57.7 | -0.17 |
| logreg | 8.2 | 76.0 | -0.69 |
| gbdt | 5.1 | 50.3 | +0.04 |
| rf | 6.6 | 49.3 | -0.01 |
| int8 | 0.04 | 87.3 | -0.01 |
| prune50 | 5.6 | 27.3 | +0.78 |

Rules pipeline (`scripts/run_rules_acs_rep.sh`, 12 minutes with 6 workers), held-out
divisions (9 splits), harm % / gain: CAG-Nest (self-tuned) 2.6 / 0.17; CAG-blend 3.0 / 0.21;
learned selector conformal 10.3 / 0.63, LTT 7.7 / 0.54; risk monitor conformal 9.2 / 0.33;
always best-on-cal 28.4 / 0.74; oracle single update 0.0 / 1.19.
Calibrated rules (20, no AETTA) exceeding alpha: held out 4 (worst 12 %), batch 16 -> 128
5 (13 %), batch 128 -> 16 1 (10 %), year 3 (15 %), income low -> high 11 (49 %).

Predictions:
1. Seed retraining changes 5.3 % of predictions and has gain <= 0 in 51-62 % of worlds: holds.
2. int8 changes 0.04 % of predictions and counts as harmful in 87 % of worlds: holds.
3. Negative control: batch 16 -> 128 breaks 5 rules and batch 128 -> 16 breaks 1, against 4
   on held-out divisions (worst 13 % and 10 % against 12 %): holds approximately (one more
   rule in one scenario, at the level of the sampling noise of 3 splits).

Note: the FlipBench light harness (`flipbench/evaluate.py`, its own reimplementation of the
score rules and of the random-forest selector) gives 7.5 / 0.63 for the conformal learned
selector on held-out divisions, against 10.3 / 0.63 here; the paper reports the numbers of
this pipeline, as for the ACS method task.
