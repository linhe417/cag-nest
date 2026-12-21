# Protocol: point-wise baselines (registered 2026-12-22, before any baseline is run)

## Question

Does CAG-Nest gain more than two simpler point-wise rules that use the same
flip sets, the same splits and the same domain-level calibration? This tests
whether its point law and sensitivity bound matter, or whether any point-wise
gate with conformal calibration would do as well.

## Splits and data

Exactly the held-out splits of the existing `rules_review_*.json` files, rebuilt
from the same seeds by `prep_cache.split_of` (reference R, calibration C, test
T), with the 10-update method menu (bn, tent, tent_hi, pl, eata, sar, deyo,
lame, t3a, cotta) and alpha = 0.1:

- CIFAR-100-C, ResNet-26 (`cifar100c_r26_10`): 15 held-out corruption types,
  one split each (the splits of `rules_review_heldout__cifar100c_r26_10.json`).
- ImageNet-C, ResNet-50 (`imagenetc_r50_10`): 15 held-out corruption types,
  one split each (`rules_review_heldout__imagenetc_r50_10.json`).
- ImageNet-R, ResNet-50 (`imagenetr_10`): 15 held-out rendition types, two
  splits each (the held-out keys of `rules_review_imagenetr_10.json`).

CIFAR-10-C is development data and is not used. CAG-Nest, CAG-blend, the
expected-gain rule ("gate, no Gamma") and the oracle are read per test domain
from those files; nothing about them is recomputed or retuned.

## Baselines

Both use only label-free quantities at test time. Their realised gain on a
test domain is the mean of h over the batch, with h = 0 on points where f0 is
kept.

1. **Confidence-difference gate (CDG).** For update a and threshold tau, use
   f_a on the flips with conf_a(x) - conf_0(x) > tau (max-softmax
   confidences) and f0 elsewhere. The update is the one with the largest sum
   of conf_a - conf_0 over its kept flips, divided by m; it is deployed iff
   that sum is positive. tau runs over 30 equally spaced values in
   [-0.2, 0.9] (larger = more conservative) and is calibrated by the same
   conformal step as CAG-Nest (`rules_local.calibrate_apply`: largest
   harmful grid point as the score, next grid point above the
   ceil((n+1)(1-alpha))-th score). Uncalibrated variant: tau = 0.
2. **Direct GBDT gain regression (GBR).** A gradient-boosted regressor
   predicts h of each flip from the same label-free features as the CAG-Nest
   point law (`pair_point.feats_v3`, out-of-fold transition encodings on R,
   same hyperparameters: 500 iterations, learning rate 0.05, 15 leaves, L2
   1.0, squared loss, seed 0), fitted on all flips of all updates on R.
   Each update keeps the flips with predicted h > 0; the update with the
   largest predicted gain (sum of predicted h over kept flips divided by m)
   is chosen; it is deployed iff that predicted gain exceeds a threshold
   lambda. lambda runs over the 30 thresholds of `rules_review.TAUS`
   (linspace(-0.05, 0.25, 30)) and is calibrated by the same conformal step.
   Uncalibrated variant: lambda = 0.

Neither baseline is tuned on C or T; no choice above was made after seeing a
baseline result.

## Metrics

Per setting: harm rate (share of test domains, pooled over splits, where the
rule deploys and the realised gain is <= 0), mean gain in points, and the
share of test domains deployed. 95 % bootstrap intervals over splits for the
gain difference to CAG-Nest.

## Criteria (for the claim "CAG-Nest beats simpler point-wise rules")

1. In each setting, CAG-Nest gains more than calibrated CDG.
2. In each setting, CAG-Nest gains at least as much as calibrated GBR minus
   0.3 points.
3. Calibrated CDG and calibrated GBR keep harm <= 12 % held out (as for the
   other baselines); a rule above 12 % is reported but not counted as a
   competitor.

## Predictions (not criteria)

- CDG gains clearly less than CAG-Nest: confidence rises on most flips of a
  collapsing update, so its gate keeps harmful flips.
- GBR is close to CAG-Nest (within 1 point) on CIFAR-100-C and ImageNet-C,
  as the expected-gain rule already is; on ImageNet-R its harm is higher.
- Uncalibrated GBR harms more than 10 % of the domains in at least one
  setting.

## Compute

CIFAR-100-C and ImageNet-R on the local machine; ImageNet-C on NCI Gadi
(normal queue, one 48-core job). Script: `experiments/pointwise_baselines.py`.

## Change log

- 2026-12-22: CIFAR-100-C and ImageNet-R were started locally, stopped before any
  split finished (too slow on 16 cores) and run on Gadi instead (jobs 187326865,
  187326866; ImageNet-C 187322155). Same script, same splits; no result had been seen.

## Records

All three runs rebuilt exactly the splits of the rules_review files: the oracle of
every test domain agrees (checked in `pointwise_summary.py`). Harm (%) / gain
(points) held out, alpha = 0.1; CAG-Nest minus rule, 95 % bootstrap interval over
splits (`results/pointwise_summary.json`).

| Rule | CIFAR-100-C (15) | ImageNet-C (15) | ImageNet-R (30) |
|---|---|---|---|
| CAG-Nest | 0.7 / 12.75 | 0.0 / 16.86 | 5.0 / 4.53 |
| GBR, calibrated | 0.0 / 12.57 (+0.18 [0.01, 0.38]) | 0.3 / 16.81 (+0.05 [0.03, 0.08]) | 5.8 / 4.52 (+0.02 [-0.09, 0.12]) |
| GBR, uncalibrated | 0.0 / 12.57 | 0.3 / 16.81 | 5.8 / 4.52 |
| CDG, calibrated | 4.3 / 0.00, deploys 5 % (+12.75 [9.68, 15.79]) | 0.7 / 15.37 (+1.49 [1.39, 1.60]) | 5.2 / 0.06, deploys 16 % (+4.48 [3.63, 5.33]) |
| CDG, uncalibrated | 52.0 / -1.37 | 0.0 / 14.08 | 26.2 / 2.19 |
| Best single update (oracle) | - / 9.75 | - / 15.70 | - / 3.96 |

Criteria: 1 met in all three settings (CAG-Nest gains more than calibrated CDG);
2 met in all three (CAG-Nest is 0.02-0.18 points above calibrated GBR, never
below it); 3 met (calibrated CDG 0.7-5.2 %, calibrated GBR 0.0-5.8 %).

Predictions: CDG gains clearly less - true. GBR within 1 point of CAG-Nest on
CIFAR-100-C and ImageNet-C - true (0.18 and 0.05). GBR harm higher on ImageNet-R -
true but small (5.8 vs 5.0 %). Uncalibrated GBR harms more than 10 % somewhere -
false (at most 5.8 %; calibration never changed its decisions held out).

Reading: a direct regression of the flip gain on the same features, with the same
gate and calibration, matches CAG-Nest to within 0.2 points. The gain comes from the
learned point law and the gate, not from the sensitivity bound, consistent with the
expected-gain ablation. Confidence differences are not a usable gate: calibrated CDG
abstains almost everywhere on CIFAR-100-C and ImageNet-R, and uncalibrated it harms
26-52 % of those domains.
